# ResumeIQ — Architecture

## System Overview

ResumeIQ is a client-side web application that analyzes resumes using the Anthropic Claude API.
All processing happens in the browser — no backend server is required.

## Web App Flow

```
┌─────────────┐     PDF file      ┌──────────────┐
│    User     │ ───────────────►  │   Browser    │
│             │                   │  (index.html) │
└─────────────┘                   └──────┬───────┘
                                         │
                                  PDF.js extracts text
                                         │
                                         ▼
                                  ┌──────────────┐
                                  │  Claude API  │
                                  │ (Anthropic)  │
                                  └──────┬───────┘
                                         │
                                  Returns JSON:
                                  - atsScore
                                  - skills[]
                                  - experienceDomains[]
                                  - keySkills[]
                                  - strengths[]
                                  - gaps[]
                                  - suggestions[]
                                         │
                                         ▼
                                  ┌──────────────┐
                                  │  Chart.js    │
                                  │  renders UI  │
                                  └──────────────┘
```

## Fine-tuned Model Flow (model_training/)

```
Resume text dataset (CSV)
         │
         ▼
  Tokenize with DistilBERT tokenizer
         │
         ▼
  Fine-tune DistilBERT (5 epochs)
         │
         ▼
  Saved model (./resume_classifier_final/)
         │
         ▼
  classify_resume(text) → "Strong" / "Weak" + confidence %
```

## Key Design Decisions

1. **Single HTML file** — easier to deploy, no build step needed
2. **Client-side PDF parsing** — no file upload to a server, better privacy
3. **DistilBERT over BERT** — 40% smaller, 60% faster, ~97% of BERT's accuracy
4. **JSON-structured Claude output** — reliable parsing, easy to render as charts
