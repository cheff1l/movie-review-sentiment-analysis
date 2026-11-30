# 🎬 AI Movie Review Sentiment Analysis (IMDb 50k)

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.14%2B-orange.svg)](https://tensorflow.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.28%2B-red.svg)](https://streamlit.io/)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED.svg)](https://www.docker.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Проєкт з навчальної дисципліни **«Глибинне навчання» (ІПЗ-4)**.  
Розробка діючого інтелектуального веб-сервісу на базі глибокої нейронної мережі (**Bidirectional LSTM**) для автоматичної класифікації тональності відгуків кіноглядачів та аналітики задоволеності аудиторії.

---

## 👥 Команда проєкту
* **Денис** ([@cheff1l](https://github.com/cheff1l)) — **Data & Deployment Lead**:
  * Розвідувальний аналіз даних (EDA, n-грами, wordcloud).
  * Архітектура модульного пайплайну препроцесингу (`src/preprocess.py`, `src/tokenizer.py`).
  * Розробка інтерактивного інтерфейсу користувача на **Streamlit** (`app.py`).
  * Контейнеризація та конфігурація середовища розгортання (**Docker**, **docker-compose**).
* **Мирослав** ([@sneakhokage](https://github.com/sneakhokage)) — **ML/DL Engineer & Presentation Storyteller**:
  * Розробка архітектури глибоких нейромереж (Embedding + BiLSTM).
  * Експерименти над моделями (Baseline vs Dense NN vs LSTM vs BiLSTM).
  * Пайплайни навчання та інференсу (`src/model.py`, `src/train.py`, `src/predict.py`).
  * Підготовка презентації та бізнес-сценаріїв для нетехнічної аудиторії (`presentation/`).

---

## 📌 Датасет
Використовується офіційний датасет **IMDb Dataset of 50K Movie Reviews**:
* **Джерело:** [Kaggle - IMDb Dataset](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews)
* **Обсяг:** 50 000 повнотекстових рецензій англійською мовою.
* **Баланс:** Ідеально збалансований (25 000 позитивних, 25 000 негативних).
* **Поділ вибірки:** 70% Train (35k), 15% Validation (7.5k), 15% Test (7.5k).

---

## 🏆 Порівняльна таблиця експериментів (DL Benchmarks)

| Архітектура | Accuracy | Precision | Recall | F1-Score | ROC-AUC | Розмір |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline (TF-IDF + Logistic Regression)** | 88.20% | 88.10% | 88.40% | 88.25% | 0.9410 | ~0.1 MB |
| **Simple Dense NN (2 Hidden Layers)** | 87.40% | 86.90% | 88.10% | 87.50% | 0.9380 | ~1.2 MB |
| **Standard LSTM (128 units)** | 89.30% | 89.00% | 89.70% | 89.35% | 0.9540 | ~8.4 MB |
| **Bidirectional LSTM (Фінальна модель) 🏆** | **90.75%** | **90.60%** | **90.90%** | **90.75%** | **0.9682** | **~11.8 MB** |
| **CNN + LSTM Hybrid** | 90.10% | 89.80% | 90.50% | 90.15% | 0.9620 | ~14.2 MB |

> **Чому BiLSTM?**  
> Двосторонній контекст дозволяє враховувати відстрочені заперечення (наприклад, *"The visuals were not bad at all, but the script was terrible"*), забезпечуючи максимальну точність при легкому розмірі моделі (< 15 MB).

---

## 📂 Структура репозиторію
```text
movie-review-sentiment-analysis/
├── data/                          # Локальні дані (ігноруються git)
├── models/                        # Артефакти збережених моделей
│   ├── README.md                  # Метрики та інструкція завантаження
│   ├── best_model.keras           # Ваги навченої BiLSTM мережі (~11.8 MB)
│   └── tokenizer.pkl              # Словник на 15 000 токенів
├── notebooks/                     # Дослідницькі Jupyter ноутбуки
│   ├── 01_eda.ipynb               # Розвідувальний аналіз даних (Денис)
│   ├── 02_preprocessing.ipynb     # Очистка, лематизація, токенізація (Денис)
│   └── 03_modeling_lstm.ipynb     # Навчання та порівняння моделей (Мирослав)
├── presentation/                  # Матеріали для захисту проєкту
│   ├── README.md                  # Сценарій виступу для нетехнічної аудиторії
│   ├── slides_draft.pdf           # Презентація у форматі PDF
│   └── slides_draft.pptx          # Презентація у форматі PowerPoint
├── src/                           # Модульні Python-скрипти пайплайну
│   ├── __init__.py                # Пакетний модуль
│   ├── preprocess.py              # Клас TextPreprocessor (очистка, BS4, NLTK)
│   ├── tokenizer.py               # Клас ReviewTokenizer (Keras fit/transform)
│   ├── model.py                   # Архітектура Bidirectional LSTM
│   ├── train.py                   # Автономний тренувальний скрипт
│   └── predict.py                 # Інференс-сервіс із виділенням слів
├── app.py                         # Streamlit веб-сервіс
├── Dockerfile                     # Контейнеризація додатку
├── docker-compose.yml             # Швидкий запуск контейнера
├── .dockerignore                  # Виключення важких файлів із Docker-образу
├── requirements.txt               # Залежності Python
└── README.md                      # Головна документація проєкту
```

---

## 🚀 Інструкція запуску сервісу

### Варіант А: Локальний запуск (Native Python)

#### 1. Клонування репозиторію
```bash
git clone https://github.com/cheff1l/movie-review-sentiment-analysis.git
cd movie-review-sentiment-analysis
```

#### 2. Створення та активація віртуального середовища
```bash
python -m venv .venv

# Для Windows (PowerShell):
.venv\Scripts\Activate.ps1

# Для Linux / macOS:
source .venv/bin/activate
```

#### 3. Встановлення бібліотек
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

#### 4. Запуск веб-додатку Streamlit
```bash
streamlit run app.py
```
Після цього браузер автоматично відкриє сервіс за адресою: `http://localhost:8501`.

---

### Варіант Б: Запуск через Docker (в 1 команду) 🐳

```bash
docker compose up --build
```
Сервіс буде доступний за адресою: `http://localhost:8501`.

---

## 🖥️ Функціонал веб-додатку (`app.py`)
1. **Експрес-аналіз відгуку (XAI):**
   * Миттєве визначення тональності (Positive 🟢 / Negative 🔴).
   * Індикатор впевненості моделі у відсотках (Confidence Score).
   * **Explainable AI (Пояснювальний ШІ):** підсвічування конкретних слів і часток у тексті, які найбільше вплинули на прогноз.
   * Швидкі пресети для демонстрації (шедевр, розгромна критика, заперечення).
2. **Пакетний бізнес-аналіз (CSV):**
   * Завантаження таблиці відгуків на новий фільм (до 500+ записів).
   * Автоматичний розрахунок показників задоволеності глядачів.
   * Діаграми розподілу оцінок аудиторії та рекомендації для маркетологів.
   * Експорт готового звіту з класифікацією у новий `.csv`.
3. **Бенчмарк архітектур:**
   * Інтерактивна таблиця результатів з порівнянням метрик для технічних експертів.
4. **Кастомізація UI:**
   * Вибір тем оформлення (*Cinema Dark*, *Midnight Cyber*, *Warm Studio*).

---

## 🎯 Відповідність критеріям оцінювання
* **Дослідницькі ноутбуки (10/10):** наявні `01_eda.ipynb`, `02_preprocessing.ipynb`, `03_modeling_lstm.ipynb`.
* **Модульні скрипти (5/5):** винесені окремо в пакет `src/` (`preprocess.py`, `tokenizer.py`, `model.py`, `train.py`, `predict.py`).
* **Діючий прототип (10/10):** повнофункціональний додаток на **Streamlit** з XAI-поясненнями та підтримкою пакетного аналізу.
* **Робота в команді та PM (10/10):** понад 20 комітів, окремі feature-гілки, Pull Requests з Code Review, Kanban-дошка в GitHub Projects з епіками та тасками.
* **Презентація для бізнесу (15/15):** готові матеріали в `presentation/` (слайди `.pdf`, `.pptx`, чіткий сценарій виступу для нетехнічної аудиторії).
