## Принцип работы

**Проблема:** в multilabel у сэмпла мало позитивов и много негативов → BCE доминируется лёгкими «нет», модель смещается в сторону предсказания 0 по всем классам.

**Два асимметричных механизма:**

1. **Asymmetric Focusing** — раздельные γ⁺/γ⁻ (в отличие от Focal Loss, где γ общий):

   - `L⁺ = (1−p)^{γ⁺}·log(p)`
   - `L⁻ = p̂^{γ⁻}·log(1−p̂)`, где `p̂ = max(1−p+m, 0)` → лёгкие негативы динамически получают вес ≈ 0

2. **Asymmetric Clipping (сдвиг m/clip)** — `p̂ = max(p + m, 0)` для негативов: обнуляет градиент от тривиальных негативов и снижает влияние «mislabeled»-негативов (помеченных неверно позитивов).

BCE = частный случай ASL при γ⁺=γ⁻=0, m=0. В ASL не нужен α-баланс, как в Focal.

## Реализация (timm)

```python

import torch
from timm.loss import AsymmetricLossMultiLabel

loss_fn = AsymmetricLossMultiLabel(gamma_neg=4, gamma_pos=0, clip=0.05)
logits = torch.randn(8, 50, requires_grad=True)     # (B, C) — logits, sigmoid внутри
targets = (torch.rand(8, 50) < 0.05).float()        # multi-hot (B, C)
loss = loss_fn(logits, targets)
loss.backward()

```

## Примеры с transformer-моделями (найдены в реальных репо)

| Репо                                                                                                                                                             | Модель                                                                       |
| ---------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------- |
| [AIRI-Institute/hybrid_uncertainty_estimation](https://github.com/AIRI-Institute/hybrid_uncertainty_estimation/blob/main/src/ue4nlp/transformers_regularized.py) | BERT/Electra + кастомный `Trainer.compute_loss` с `AsymmetricLossMultiLabel` |
| [AyushCipher/Dark-Pattern-Detector](https://github.com/AyushCipher/Dark-Pattern-Detector/blob/main/ml/train_classifier.py)                                       | DistilBERT + LoRA, multilabel                                                |
| [TianyuFeng1110/new](https://github.com/TianyuFeng1110/new/blob/main/models/RGCN.py)                                                                             | PubMedBERT → multilabel-голова + timm ASL                                    |
| [kaumini/Emotion-Classification](https://github.com/kaumini/Emotion-Classification)                                                                              | Текст-трансформер, ASL + per-class `pos_weight`                              |
| [vbin0282/BEiT fine-tune](https://github.com/vbin0282/VAIPE_2022)                                                                                                | Vision transformer (BEiT) + ASL                                              |

В `transformers` ASL **не встроено** — стандартно там `BCEWithLogitsLoss`. Подключение через override `compute_loss`:

```python {train_bert_multilabel_asl.py}

import torch
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          Trainer, TrainingArguments, DataCollatorWithPadding)
from timm.loss import AsymmetricLossMultiLabel



class BertASLTrainer(Trainer):
    def __init__(self, asl: AsymmetricLossMultiLabel, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.asl = asl


    def compute_loss(self, model, inputs, return_outputs=False, **kw):
        labels = inputs.pop("labels")            # (B, C) multi-hot
        outputs = model(**inputs)                # logits (B, C)
        loss = self.asl(outputs.logits, labels.float())  # sigmoid внутри ASL
        return (loss, outputs) if return_outputs else loss

model = AutoModelForSequenceClassification.from_pretrained(
    "roberta-base", num_labels=C,
    problem_type="multi_label_classification")   # sigmoid при predict

tokenizer = AutoTokenizer.from_pretrained("roberta-base")

asl = AsymmetricLossMultiLabel(gamma_neg=4, gamma_pos=0, clip=0.05,
                               reduction="batchmean")

trainer = BertASLTrainer(asl, args=TrainingArguments(...),
                         train_dataset=train_ds, eval_dataset=eval_ds,
                         data_collator=DataCollatorWithPadding(tokenizer))
trainer.train()

```

## Рекомендации по гиперпараметрам

| Параметр         | Дефолт             | Рекомендация                                                                                              |
| ---------------- | ------------------ | --------------------------------------------------------------------------------------------------------- |
| `gamma_pos` (γ⁺) | 0                  | **Держать 0** — позитивы редки, их градиент должен остаться максимальным                                  |
| `gamma_neg` (γ⁻) | 4                  | Главная «ручка» асимметрии. Чем сильнее дисбаланс, тем больше: COCO — 4, Open Images — 7. Тюнинг: 0–7     |
| `clip` (m)       | 0.05               | Сдвиг вероятности негатива. 0.1+ — агрессивнее, полезно при шумной разметке                               |
| `reduction`      | `batchmean` (timm) | Официальная версия репо делает `-loss.sum()` — масштабируется с batch size, при переносе учтите lr        |
| AMP/fp16         | —                  | Форсите `logits.float()` перед loss (timm делает это сам) — в fp16 вероятности упираются в eps и дают NaN |

Дополнительно:

- **Адаптивный режим** из статьи: γ⁻ подстраивается динамически по разности средних вероятностей Δp = p̄⁺ − p̄⁻ — упрощает подбор.
- **Калибровка**: ASL смещает порог — после обучения подберите threshold отдельно (в validate.py репо — 0.8 для COCO) и меряйте **mAP / per-label F1**, а не accuracy.
- **Долгий хвост классов**: можно комбинировать с per-class `pos_weight` в timm; для long-tail multilabel есть развитие — [Robust ASL (ICCVW 2023)](https://openaccess.thecvf.com/content/ICCVW/CVAMD/papers/Park_Robust_Asymmetric_Loss_for_Multi-Label_Long-Tailed_Learning_ICCVW_2023_paper.pdf).
- Абляция из статьи (MS-COCO): ASL 86.6% mAP vs Focal 85.1% vs BCE 84.0% (TResNet-L).
