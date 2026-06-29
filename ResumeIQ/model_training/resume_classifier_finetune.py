# ============================================================
# RESUME CLASSIFIER — Fine-tuning with HuggingFace + Kaggle
# Model: distilbert-base-uncased (lightweight, fast to train)
# Task: Classify resumes as "Strong" (1) or "Weak" (0)
#
# HOW TO USE:
#   1. Upload this file to a Kaggle Notebook
#   2. Set Runtime → Accelerator → GPU (T4)
#   3. Run all cells top to bottom
# ============================================================


# ── CELL 1: Install dependencies ────────────────────────────
# Run this cell first, then restart the kernel if prompted

# !pip install transformers datasets scikit-learn --quiet


# ── CELL 2: Imports ─────────────────────────────────────────

import pandas as pd
import numpy as np
import torch
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding,
)
from datasets import Dataset
import warnings
warnings.filterwarnings("ignore")

# Check if GPU is available
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"✅ Using device: {device}")


# ── CELL 3: Create sample dataset ───────────────────────────
# In a real project, replace this with your own resume CSV.
# Your CSV should have two columns: "text" and "label" (0 or 1)
#
# To use your own data:
#   df = pd.read_csv("/kaggle/input/your-dataset/resumes.csv")

def create_sample_data():
    """
    Sample dataset of resume snippets.
    label: 1 = Strong resume, 0 = Weak resume
    """
    data = [
        # Strong resumes (label = 1)
        {"text": "Software Engineer with 5 years of experience in Python, Django, and AWS. Led a team of 4 developers to deliver a microservices platform serving 2M users. Published 2 research papers on ML optimization.", "label": 1},
        {"text": "Data Scientist skilled in TensorFlow, PyTorch, and SQL. Built a churn prediction model that reduced customer loss by 23%. MS in Computer Science from IIT Delhi.", "label": 1},
        {"text": "Full Stack Developer proficient in React, Node.js, and PostgreSQL. Developed an e-commerce platform handling $500K monthly transactions. Strong portfolio on GitHub.", "label": 1},
        {"text": "Machine Learning Engineer with expertise in NLP and computer vision. Deployed 3 production ML models. Kaggle Expert rank. Open-source contributor to HuggingFace.", "label": 1},
        {"text": "Business Analyst with 4 years at Deloitte. Automated reporting pipeline saving 20 hours/week. Proficient in Power BI, Tableau, and Excel. MBA from top-10 university.", "label": 1},
        {"text": "DevOps Engineer certified in AWS and Kubernetes. Reduced deployment time by 60% through CI/CD pipelines. Strong knowledge of Docker, Terraform, and Linux.", "label": 1},
        {"text": "Product Manager with experience launching 3 SaaS products from 0 to $1M ARR. Skilled in roadmapping, A/B testing, and stakeholder communication.", "label": 1},
        {"text": "Data Analyst with 3 years experience. Proficient in Python, R, and SQL. Created dashboards used by C-suite executives. Certified Google Data Analytics Professional.", "label": 1},
        {"text": "Cybersecurity Analyst with CEH and CISSP certifications. Identified and patched 15 critical vulnerabilities. Built SIEM monitoring for 500-endpoint network.", "label": 1},
        {"text": "Cloud Architect with 7 years AWS experience. Designed multi-region infrastructure for fintech startup. Cost optimization saved $200K annually.", "label": 1},
        {"text": "NLP Researcher with PhD in Computational Linguistics. Published 5 papers in ACL and EMNLP. Expert in transformer architectures and multilingual models.", "label": 1},
        {"text": "Frontend Engineer specializing in React and TypeScript. Improved Lighthouse performance score from 52 to 96. Mentored 3 junior developers.", "label": 1},

        # Weak resumes (label = 0)
        {"text": "I am a hardworking individual looking for a job in IT. I know some programming. I am a fast learner and team player. Available to join immediately.", "label": 0},
        {"text": "Worked at various companies doing computer stuff. Know Microsoft Office. Good communication skills. References available on request.", "label": 0},
        {"text": "Recent graduate seeking entry level position. Familiar with Java from college. Did a project on sorting algorithms. Eager to learn new things.", "label": 0},
        {"text": "Experienced in many things related to software. Have done internship. Know HTML and some CSS. Looking for opportunities to grow in a good company.", "label": 0},
        {"text": "Self-taught developer. Built a website for fun. Know a little Python and some SQL. No formal experience but willing to work hard.", "label": 0},
        {"text": "IT professional with basic knowledge of networking and databases. Used Excel extensively. Attended workshops on cloud computing.", "label": 0},
        {"text": "Passionate about data science. Completed an online course in machine learning. Made a Titanic survival prediction on Kaggle. No work experience.", "label": 0},
        {"text": "Looking to transition into tech from a non-technical background. Have strong soft skills and adaptability. Currently learning Python from YouTube.", "label": 0},
        {"text": "Computer science student. Know programming basics. Did college assignments in C++. Interested in software development as a career.", "label": 0},
        {"text": "Responsible and dedicated worker. Some experience with computers and internet. Can use social media for marketing. Good at Microsoft Word.", "label": 0},
        {"text": "Seeking a challenging role in a reputed organization. Know basics of web development. Did a 2-week internship. Willing to relocate.", "label": 0},
        {"text": "Tech enthusiast with general knowledge of software tools. Attended coding bootcamp for 1 month. Looking for a junior developer role anywhere.", "label": 0},
    ]
    return pd.DataFrame(data)

df = create_sample_data()
print(f"✅ Dataset loaded: {len(df)} samples")
print(f"   Strong resumes: {df['label'].sum()}")
print(f"   Weak resumes:   {(df['label'] == 0).sum()}")
print()
print(df.head(3)[['text', 'label']])


# ── CELL 4: Split into train / test ─────────────────────────

train_df, test_df = train_test_split(
    df, test_size=0.2, random_state=42, stratify=df['label']
)

print(f"✅ Train size: {len(train_df)} | Test size: {len(test_df)}")


# ── CELL 5: Load tokenizer ──────────────────────────────────
# distilbert is a smaller, faster version of BERT
# Perfect for Kaggle free GPU — trains in ~5 minutes

MODEL_NAME = "distilbert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

print(f"✅ Tokenizer loaded: {MODEL_NAME}")


# ── CELL 6: Tokenize the text ───────────────────────────────

def tokenize(examples):
    return tokenizer(
        examples["text"],
        truncation=True,
        max_length=256,        # Resume text is usually long; 256 tokens is enough
        padding=False,         # DataCollator handles padding dynamically
    )

# Convert pandas DataFrame → HuggingFace Dataset
train_dataset = Dataset.from_pandas(train_df.reset_index(drop=True))
test_dataset  = Dataset.from_pandas(test_df.reset_index(drop=True))

# Apply tokenization
train_dataset = train_dataset.map(tokenize, batched=True)
test_dataset  = test_dataset.map(tokenize, batched=True)

# Set format for PyTorch
train_dataset = train_dataset.rename_column("label", "labels")
test_dataset  = test_dataset.rename_column("label", "labels")
train_dataset.set_format("torch", columns=["input_ids", "attention_mask", "labels"])
test_dataset.set_format("torch",  columns=["input_ids", "attention_mask", "labels"])

print("✅ Tokenization complete")
print(f"   Sample token count: {len(train_dataset[0]['input_ids'])}")


# ── CELL 7: Load pre-trained model ──────────────────────────

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=2,              # 2 classes: Strong (1) and Weak (0)
    id2label={0: "Weak", 1: "Strong"},
    label2id={"Weak": 0, "Strong": 1},
)
model.to(device)

print(f"✅ Model loaded: {MODEL_NAME}")
total_params = sum(p.numel() for p in model.parameters())
print(f"   Total parameters: {total_params:,}")


# ── CELL 8: Define metrics ──────────────────────────────────

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    acc = accuracy_score(labels, predictions)
    return {"accuracy": acc}


# ── CELL 9: Training configuration ─────────────────────────
# These settings are tuned for Kaggle's free T4 GPU

training_args = TrainingArguments(
    output_dir="./resume_classifier",
    num_train_epochs=5,            # 5 passes over the data
    per_device_train_batch_size=8, # 8 samples per GPU step
    per_device_eval_batch_size=8,
    warmup_steps=10,               # Gradual learning rate warm-up
    weight_decay=0.01,             # Regularization to prevent overfitting
    learning_rate=2e-5,            # Standard fine-tuning LR for BERT models
    eval_strategy="epoch",         # Evaluate after every epoch
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="accuracy",
    logging_dir="./logs",
    logging_steps=5,
    fp16=torch.cuda.is_available(), # Use half-precision on GPU (faster)
    report_to="none",              # Disable W&B for simplicity
)

data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=test_dataset,
    tokenizer=tokenizer,
    data_collator=data_collator,
    compute_metrics=compute_metrics,
)

print("✅ Trainer configured")


# ── CELL 10: Train the model ────────────────────────────────
# This is where the actual fine-tuning happens!
# Expected time: ~3-6 minutes on Kaggle T4 GPU

print("🚀 Starting fine-tuning...")
print("   Watch the 'eval_accuracy' column — it should rise each epoch\n")

train_result = trainer.train()

print(f"\n✅ Training complete!")
print(f"   Total steps:    {train_result.global_step}")
print(f"   Training loss:  {train_result.training_loss:.4f}")


# ── CELL 11: Evaluate on test set ───────────────────────────

print("\n📊 Evaluating on test set...")
results = trainer.evaluate()
print(f"\n   Test Accuracy: {results['eval_accuracy']*100:.1f}%")
print(f"   Test Loss:     {results['eval_loss']:.4f}")


# ── CELL 12: Detailed classification report ─────────────────

predictions_output = trainer.predict(test_dataset)
y_pred = np.argmax(predictions_output.predictions, axis=-1)
y_true = test_df['label'].values

print("\n📋 Detailed Report:")
print(classification_report(y_true, y_pred, target_names=["Weak", "Strong"]))


# ── CELL 13: Save the fine-tuned model ─────────────────────

SAVE_PATH = "./resume_classifier_final"
trainer.save_model(SAVE_PATH)
tokenizer.save_pretrained(SAVE_PATH)

print(f"✅ Model saved to: {SAVE_PATH}")
print("   You can download this folder from Kaggle and use it anywhere.")


# ── CELL 14: Test with your own resume text ─────────────────

def classify_resume(text, model, tokenizer, device):
    """
    Pass any resume text — returns 'Strong' or 'Weak' with confidence %.
    """
    model.eval()
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=256,
        padding=True
    ).to(device)

    with torch.no_grad():
        outputs = model(**inputs)

    probs = torch.softmax(outputs.logits, dim=1).cpu().numpy()[0]
    pred_label = int(np.argmax(probs))
    label_name = "Strong ✅" if pred_label == 1 else "Weak ❌"
    confidence = probs[pred_label] * 100

    return label_name, confidence, {"Weak": f"{probs[0]*100:.1f}%", "Strong": f"{probs[1]*100:.1f}%"}


# ── Try it out! Change this text to your own resume ─────────

sample_resumes = [
    "Data Scientist with 3 years of experience in Python and machine learning. Built a fraud detection model saving $500K annually. Published research paper on NLP.",
    "Looking for a job in IT. I know basic Python and have good communication skills. Willing to learn.",
    "Senior Backend Engineer with expertise in Go, Kubernetes, and distributed systems. Led migration of monolith to microservices serving 10M users.",
]

print("\n🔍 Testing classifier on sample resumes:\n")
print("=" * 60)

for i, resume in enumerate(sample_resumes, 1):
    label, confidence, scores = classify_resume(resume, model, tokenizer, device)
    print(f"Resume {i}: {label}")
    print(f"Confidence: {confidence:.1f}%  |  Scores: {scores}")
    print(f"Text: {resume[:80]}...")
    print("-" * 60)


# ── CELL 15: What's next? ───────────────────────────────────

print("""
🎯 NEXT STEPS TO IMPROVE YOUR MODEL:

1. MORE DATA
   → Find real resume datasets on Kaggle (search "resume dataset")
   → Aim for 500+ samples for better accuracy

2. BETTER LABELS
   → Use HR professionals to label resumes as strong/weak
   → Or create rules: has quantified achievements = strong

3. ADD MORE CLASSES
   → Instead of binary, classify into: Excellent / Good / Average / Poor

4. INTEGRATE WITH ResumeIQ
   → Load saved model → replace Claude API call for classification
   → Much cheaper and faster for high-volume use

5. DEPLOY
   → Upload model to HuggingFace Hub (free)
   → Call it via HuggingFace Inference API from your web app
""")
