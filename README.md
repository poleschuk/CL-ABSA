# Aspect-Based Sentiment Analysis (ABSA)

Проект посвящён **аспектно-ориентированному анализу тональности (ABSA)**: поиску аспектов в тексте и определению тональности каждого найденного аспекта.

В репозитории представлены два эксперимента:

1. **ABSA на SemEval-2014** — модель BERT с Aspect-Aware Attention для английских отзывов о ресторанах. https://www.kaggle.com/code/johnwellingtontech/aspect-aware-attention-absa-semeval2014
2. **Кросс-лингвальный ABSA** — сравнение mBERT и XLM-R, обучение на английской разметке и перенос на русский, немецкий, испанский, китайский, французский и арабский языки. Дополнительно предусмотрена адаптация XLM-R на неразмеченных текстах целевого языка с помощью MLM.
https://www.kaggle.com/code/johnwellingtontech/cross-lingual-absa-with-unsupervised-adaptation \
https://www.kaggle.com/code/johnwellingtontech/cross-lingual-absa-with-unsupervised-adaptation-ru

Веса Модели - https://www.kaggle.com/models/johnwellingtontech/aspect-aware-attention-absa-semeval2014

## Структура репозитория

```text
.
├── Aspect_Aware_Attention_ABSA_SemEval2014.ipynb
├── Cross_Lingual_ABSA_with_unsupervised_adaptation.ipynb
├── Cross_Lingual_ABSA_with_unsupervised_adaptation_ru.ipynb
└── README.md
```

- `Aspect_Aware_Attention_ABSA_SemEval2014.ipynb` — обучение и оценка ABSA-модели на SemEval-2014.
- `Cross_Lingual_ABSA_with_unsupervised_adaptation.ipynb` — кросс-лингвальный эксперимент.
- `Cross_Lingual_ABSA_with_unsupervised_adaptation_ru.ipynb` — вариант ноутбука с русским названием/оформлением проекта.
## Как работает решение

### 1. SemEval-2014: Aspect-Aware Attention

Используется датасет **SemEval-2014 Task 4 (Restaurant)**.

Обработка выполняется в два этапа:

- **ATE (Aspect Term Extraction):** BERT определяет токены, относящиеся к аспектам. Для разметки используется схема BIO: `O`, `B-ASP`, `I-ASP`.
- **ASC (Aspect Sentiment Classification):** для каждого аспекта отдельно классифицируется тональность с учётом контекста предложения и целевого аспекта. Реализован механизм Aspect-Aware Attention.

Классы тональности: `positive`, `negative`, `neutral`, `conflict`.

В конце ноутбук объединяет оба этапа: для входного предложения извлекаются аспекты, после чего для каждого аспекта предсказывается тональность.

### 2. Cross-Lingual ABSA

Используется мультиязычный датасет **M-ABSA**. В эксперименте сравниваются следующие варианты:

- mBERT baseline;
- XLM-R baseline;
- XLM-R с Aspect-Aware Attention;
- XLM-R с Aspect-Aware Attention и Projection;
- опционально — XLM-R с Attention и Projection после MLM-адаптации на целевом языке.

ABSA-модель обучается с учителем на английских аннотациях. Тексты обучающей выборки целевого языка используются без меток для дополнительной MLM-адаптации (если включён параметр `RUN_MLM_ADAPTATION`). Разметка целевого тестового набора используется только для итоговой оценки.

Оцениваются извлечение аспектов (`ATE_F1`) и качество предсказания аспектных триплетов (`Tuple_F1`); результаты сохраняются в CSV и визуализируются в ноутбуке.

## Запуск

1. Откройте нужный `.ipynb` в Jupyter Notebook, JupyterLab или Google Colab.
2. Установите зависимости (в кросс-лингвальном ноутбуке установка выполняется в первой секции):

   ```bash
   pip install transformers==4.46.3 datasets huggingface_hub sentencepiece accelerate scikit-learn pandas matplotlib tqdm
   ```

3. Запустите ячейки ноутбука последовательно: загрузка данных, подготовка выборок, обучение, оценка и сохранение моделей.
4. Для кросс-лингвального эксперимента при необходимости измените `DOMAIN`, `TARGET_LANGS` и `RUN_MLM_ADAPTATION` в конфигурации.
5. Перенесите сохранённые веса и связанные файлы токенизатора в каталог `models/`, если они должны храниться в репозитории.

Для обучения рекомендуется использовать GPU. При запуске на CPU время обучения может значительно увеличиться.

## Данные и базовые модели

- [SemEval-2014 Task 4](https://alt.qcri.org/semeval2014/task4/)
- [Зеркало SemEval-2014 на Hugging Face](https://huggingface.co/datasets/alexcadillon/SemEval2014Task4)
- [M-ABSA](https://huggingface.co/datasets/Multilingual-NLP/M-ABSA)
- [BERT](https://huggingface.co/bert-base-uncased)
- [mBERT](https://huggingface.co/bert-base-multilingual-cased)
- [XLM-RoBERTa](https://huggingface.co/FacebookAI/xlm-roberta-base)
