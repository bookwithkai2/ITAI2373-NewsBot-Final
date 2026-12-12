# Deployment Instructions (quick start)

The complete guide is in [deployment_guide.md](deployment_guide.md). The short version:

1. **Colab:** open `notebooks/00_Run_All_in_Colab.ipynb` in Google Colab and choose Runtime > Run all.
2. **Local:**
   ```bash
   git clone https://github.com/bookwithkai2/ITAI2373-NewsBot-Final.git
   cd ITAI2373-NewsBot-Final
   pip install -r requirements.txt
   python -m spacy download en_core_web_sm
   python -m pytest -q tests
   ```
3. **No API keys are needed.** Optional keys are listed in `config/api_keys_template.txt`.
4. A web application was not built (it is an optional bonus); the deployment guide describes how the
   classes would be wrapped in a web API.
