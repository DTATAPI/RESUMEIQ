# 📄 ResumeIQ — AI-Powered Resume Analyzer

> Upload any resume and get instant ATS scores, skills breakdown, visual charts, and actionable career insights — powered by Claude AI.

![Python](https://img.shields.io/badge/Python-3.10+-blue?style=flat-square&logo=python)
![HuggingFace](https://img.shields.io/badge/HuggingFace-Transformers-orange?style=flat-square&logo=huggingface)
![Claude API](https://img.shields.io/badge/Anthropic-Claude%20API-blueviolet?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)

---

## ✨ Features

- 📤 **PDF Resume Upload** — drag & drop or click to browse
- 🎯 **ATS Score** — animated score showing resume strength (0–100)
- 📊 **Skills Bar Chart** — breakdown across Technical, Communication, Leadership, etc.
- 🍩 **Experience Doughnut Chart** — time split across domains
- 🏷️ **Key Skills Detection** — auto-detects 8–14 skills from the resume
- ✅ **Strengths & Gaps** — clear visual list of what works and what's missing
- 💡 **AI Recommendations** — 4 prioritized, actionable suggestions
- 🤖 **Fine-tuned Classifier** — local DistilBERT model to classify resumes as Strong/Weak

---

## 📁 Project Structure

```
ResumeIQ/
│
├── web_app/
│   └── index.html              # Full web app (single file, deployable anywhere)
│
├── model_training/
│   └── resume_classifier_finetune.py   # Fine-tune DistilBERT on Kaggle (free GPU)
│
├── docs/
│   └── architecture.md         # How the system works
│
├── .gitignore
└── README.md
```

---

## 🚀 Quick Start

### 1. Run the Web App

No installation needed. Just open `web_app/index.html` in any browser.

You'll need a free [Anthropic API key](https://console.anthropic.com/) — enter it in the UI when prompted.

### 2. Deploy Online (Free Options)

| Platform | Steps |
|---|---|
| **Netlify** | Drag `web_app/` folder to [netlify.com/drop](https://netlify.com/drop) |
| **GitHub Pages** | Settings → Pages → deploy from `web_app/` folder |
| **Vercel** | `vercel --prod` inside the `web_app/` folder |

### 3. Fine-tune the Resume Classifier (Kaggle)

1. Go to [kaggle.com](https://kaggle.com) → New Notebook
2. Upload `model_training/resume_classifier_finetune.py`
3. Set **Accelerator → GPU T4** (free)
4. Run all cells (~5 minutes)

---

## 🧠 How It Works

```
User uploads PDF
       ↓
PDF.js extracts text in the browser
       ↓
Text sent to Claude API (claude-sonnet-4-6)
       ↓
Claude returns structured JSON:
  - ATS Score
  - Skills breakdown
  - Experience domains
  - Key skills
  - Strengths & Gaps
  - Recommendations
       ↓
Chart.js renders charts
Results displayed to user
```

---

## 🤖 Fine-tuned Model (DistilBERT)

The `model_training/` folder contains a complete fine-tuning script using HuggingFace Transformers:

- **Base model:** `distilbert-base-uncased`
- **Task:** Binary classification (Strong ✅ / Weak ❌)
- **Training time:** ~5 minutes on Kaggle free GPU
- **Libraries:** `transformers`, `datasets`, `scikit-learn`, `torch`

To improve accuracy, replace the sample data with a real resume dataset from Kaggle.

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| Frontend | HTML, CSS, JavaScript (vanilla) |
| PDF Parsing | PDF.js |
| Charts | Chart.js |
| AI Analysis | Anthropic Claude API (`claude-sonnet-4-6`) |
| ML Model | HuggingFace Transformers (DistilBERT) |
| Training | PyTorch + HuggingFace Trainer API |

---

## 📌 Requirements

**Web App:** No installation — runs entirely in the browser.

**Model Training (Python):**
```bash
pip install transformers datasets scikit-learn torch
```

---

## 🔑 API Key Setup

The web app asks for your Anthropic API key at runtime (it's never stored).

To get a key:
1. Sign up at [console.anthropic.com](https://console.anthropic.com)
2. Go to **API Keys** → Create new key
3. Paste it into the ResumeIQ UI

> ⚠️ Never commit your API key to GitHub. Use environment variables in production.

---

## 🗺️ Roadmap

- [ ] Job description input for gap matching
- [ ] Export results to PDF report
- [ ] Multi-resume batch analysis
- [ ] Deploy fine-tuned model to HuggingFace Hub
- [ ] Backend API (FastAPI) to hide the API key from users

---

## 👤 Author

**Dian Michael A**
B.Tech — Artificial Intelligence & Data Science
Mohamed Sathak Engineering College

---

## 📄 License

MIT License — free to use, modify, and distribute.
