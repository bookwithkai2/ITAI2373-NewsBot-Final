"""
Named entity recognition, relationship extraction and knowledge graph construction.

* Entities: spaCy NER with light normalization (drops "the", possessives), plus person roles/titles
  taken from appositions and title words ("CEO Tim Cook", "Tim Cook, chief executive of Apple").
* Relationships: dependency patterns linking two entities in one sentence
  (subject-verb-object, "X of Y" titles, "X in Y" locations, appositions).
* Knowledge graph: networkx graph of entities (nodes) with co-occurrence and typed relation edges;
  supports central entity ranking and path finding between two entities.
"""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from itertools import combinations
from typing import Dict, Iterable, List, Optional, Tuple

import networkx as nx
import pandas as pd

from ..utils.helpers import load_spacy

KEY_TYPES = {"PERSON", "ORG", "GPE", "LOC", "NORP", "EVENT", "PRODUCT", "DATE", "MONEY", "WORK_OF_ART", "FAC"}
GRAPH_TYPES = {"PERSON", "ORG", "GPE", "LOC", "EVENT", "PRODUCT", "NORP"}
TITLE_WORDS = {"prime", "president", "minister", "chancellor", "secretary", "chief", "executive", "ceo", "chairman",
               "director", "leader", "manager", "coach", "spokesman", "spokeswoman", "governor", "senator",
               "mayor", "king", "queen", "prince", "judge", "founder", "head", "captain", "editor", "analyst"}


def normalize_entity(text: str) -> str:
    text = re.sub(r"^(the|The)\s+", "", text.strip())
    text = re.sub(r"['’]s$", "", text)
    return re.sub(r"\s+", " ", text).strip(" .,")


class EntityRelationshipMapper:
    """spaCy based entity, role and relationship extraction with a knowledge graph."""

    def __init__(self, spacy_model: str = "en_core_web_sm", nlp=None):
        self.nlp = nlp or load_spacy(spacy_model)
        self.graph = nx.Graph()
        self.mentions = Counter()
        self.entity_types: Dict[str, Counter] = defaultdict(Counter)

    def _doc(self, text_or_doc):
        return text_or_doc if hasattr(text_or_doc, "ents") else self.nlp(str(text_or_doc)[:100000])

    # ------------------------------------------------------------------ entities
    def extract_entities(self, article_text, types: Optional[set] = None) -> List[Dict]:
        """Entities with label, description, normalized form and (for people) role/title."""
        doc = self._doc(article_text)
        types = types or KEY_TYPES
        out = []
        for ent in doc.ents:
            if ent.label_ not in types:
                continue
            name = normalize_entity(ent.text)
            if len(name) < 2:
                continue
            item = {"text": ent.text, "entity": name, "label": ent.label_,
                    "start": ent.start_char, "end": ent.end_char, "sentence": ent.sent.text}
            if ent.label_ == "PERSON":
                role = self._role_for(ent)
                if role:
                    item["role"] = role
            out.append(item)
        return out

    @staticmethod
    def _role_for(ent) -> Optional[str]:
        """Title before the name ("Prime Minister Tony Blair") or apposition ("Blair, the prime minister")."""
        doc = ent.doc
        i = ent.start - 1
        while i >= max(ent.start - 4, ent.sent.start) and doc[i].text.lower() in TITLE_WORDS and not doc[i].ent_type_:
            i -= 1  # walk back over contiguous title words only ("Prime Minister", "chief executive")
        if i < ent.start - 1:
            return doc[i + 1:ent.start].text.strip(" ,")
        for tok in ent.root.children:
            if tok.dep_ == "appos":
                words = {w.text.lower() for w in tok.subtree}
                if words & TITLE_WORDS:
                    return " ".join(w.text for w in tok.subtree)[:80]
        return None

    # ------------------------------------------------------------------ relationships
    def extract_relationships(self, article_text) -> List[Dict]:
        """(subject, relation, object) triples where both ends are named entities."""
        doc = self._doc(article_text)
        triples = []
        for sent in doc.sents:
            ents = [e for e in sent.ents if e.label_ in GRAPH_TYPES]
            if len(ents) < 2:
                continue
            tok2ent = {}
            for e in ents:
                for t in e:
                    tok2ent[t.i] = e
            for tok in sent:
                # subject - verb - object (or verb + preposition + object)
                if tok.pos_ == "VERB":
                    subj = [tok2ent[c.i] for c in tok.children if c.dep_ in {"nsubj", "nsubjpass"} and c.i in tok2ent]
                    objs = [(tok2ent[c.i], tok.lemma_) for c in tok.children if c.dep_ in {"dobj", "attr"} and c.i in tok2ent]
                    for prep in (c for c in tok.children if c.dep_ in {"prep", "agent"}):
                        objs += [(tok2ent[p.i], f"{tok.lemma_} {prep.text.lower()}") for p in prep.children
                                 if p.dep_ == "pobj" and p.i in tok2ent]
                    for s in subj:
                        for o, rel in objs:
                            if s is not o:
                                triples.append(self._triple(s, rel, o, sent))
                # "X of Y" and "X in Y" (e.g. "chief executive of Apple", "Apple in California")
                if tok.dep_ == "pobj" and tok.i in tok2ent and tok.head.dep_ == "prep":
                    head = tok.head.head
                    if head.i in tok2ent and tok2ent[head.i] is not tok2ent[tok.i]:
                        rel = {"of": "of", "in": "located in", "at": "at", "for": "for"}.get(tok.head.text.lower())
                        if rel:
                            triples.append(self._triple(tok2ent[head.i], rel, tok2ent[tok.i], sent))
                # apposition between two entities
                if tok.dep_ == "appos" and tok.i in tok2ent and tok.head.i in tok2ent:
                    triples.append(self._triple(tok2ent[tok.head.i], "is", tok2ent[tok.i], sent))
        seen, unique = set(), []
        for t in triples:
            key = (t["subject"], t["relation"], t["object"])
            if key not in seen:
                seen.add(key)
                unique.append(t)
        return unique

    @staticmethod
    def _triple(s, rel, o, sent) -> Dict:
        return {"subject": normalize_entity(s.text), "subject_type": s.label_, "relation": rel,
                "object": normalize_entity(o.text), "object_type": o.label_, "sentence": sent.text.strip()}

    # ------------------------------------------------------------------ knowledge graph
    def build_knowledge_graph(self, articles: Iterable, article_ids: Optional[Iterable] = None,
                              min_cooccurrence: int = 1, batch_size: int = 32) -> nx.Graph:
        """Add entities and relations from many articles to the graph (nlp.pipe for speed)."""
        texts = [str(a)[:100000] for a in articles]
        ids = list(article_ids) if article_ids is not None else list(range(len(texts)))
        pair_counts = Counter()
        for doc, aid in zip(self.nlp.pipe(texts, batch_size=batch_size), ids):
            ents = {(normalize_entity(e.text), e.label_) for e in doc.ents if e.label_ in GRAPH_TYPES}
            for name, label in ents:
                self.mentions[name] += 1
                self.entity_types[name][label] += 1
                if not self.graph.has_node(name):
                    self.graph.add_node(name, mentions=0, articles=set())
                self.graph.nodes[name]["mentions"] += 1
                self.graph.nodes[name]["articles"].add(aid)
            for a, b in combinations(sorted(n for n, _ in ents), 2):
                pair_counts[(a, b)] += 1
            for t in self.extract_relationships(doc):
                self._add_edge(t["subject"], t["object"], relation=t["relation"])
        for (a, b), w in pair_counts.items():
            if w >= min_cooccurrence:
                self._add_edge(a, b, weight=w)
        for n in self.graph.nodes:
            self.graph.nodes[n]["label"] = self.entity_types[n].most_common(1)[0][0] if self.entity_types[n] else "?"
        return self.graph

    def _add_edge(self, a, b, weight: int = 0, relation: Optional[str] = None):
        if a == b:
            return
        for n in (a, b):
            if not self.graph.has_node(n):
                self.graph.add_node(n, mentions=0, articles=set())
        if self.graph.has_edge(a, b):
            data = self.graph[a][b]
            data["weight"] = data.get("weight", 0) + weight
            if relation:
                data.setdefault("relations", Counter())[relation] += 1
        else:
            self.graph.add_edge(a, b, weight=weight, relations=Counter({relation: 1}) if relation else Counter())

    def key_entities(self, n: int = 15, label: Optional[str] = None) -> pd.DataFrame:
        """Most central entities (degree centrality weighted by mentions)."""
        if not self.graph.number_of_nodes():
            return pd.DataFrame()
        cent = nx.degree_centrality(self.graph)
        rows = [{"entity": e, "label": self.graph.nodes[e].get("label"), "mentions": self.graph.nodes[e].get("mentions", 0),
                 "degree_centrality": round(c, 4)} for e, c in cent.items()]
        df = pd.DataFrame(rows)
        if label:
            df = df[df["label"] == label]
        return df.sort_values(["mentions", "degree_centrality"], ascending=False).head(n).reset_index(drop=True)

    def find_entity_connections(self, entity1: str, entity2: str, max_paths: int = 3) -> Dict:
        """Direct relation, shared articles and shortest paths between two entities."""
        g = self.graph
        resolve = lambda q: next((n for n in g.nodes if n.lower() == q.lower()), None) or \
            next((n for n in sorted(g.nodes, key=lambda x: -g.nodes[x].get("mentions", 0)) if q.lower() in n.lower()), None)
        a, b = resolve(entity1), resolve(entity2)
        if not a or not b:
            return {"found": False, "message": f"Unknown entity: {entity1 if not a else entity2}"}
        result = {"found": True, "entity1": a, "entity2": b, "direct": g.has_edge(a, b)}
        if result["direct"]:
            edge = g[a][b]
            result["co_mentions"] = edge.get("weight", 0)
            result["relations"] = dict(edge.get("relations", {}))
        result["shared_articles"] = len(g.nodes[a].get("articles", set()) & g.nodes[b].get("articles", set()))
        try:
            paths = list(nx.all_shortest_paths(g, a, b))[:max_paths]
            result["paths"] = paths
            result["distance"] = len(paths[0]) - 1 if paths else None
        except nx.NetworkXNoPath:
            result["paths"], result["distance"] = [], None
        return result

    def subgraph(self, top_n: int = 30, min_weight: int = 3) -> nx.Graph:
        """Top entities and their strong links, for plotting."""
        top = [e for e, _ in self.mentions.most_common(top_n)]
        sg = self.graph.subgraph(top).copy()
        sg.remove_edges_from([(u, v) for u, v, d in sg.edges(data=True) if d.get("weight", 0) < min_weight])
        sg.remove_nodes_from([n for n in list(sg.nodes) if sg.degree(n) == 0])
        return sg
