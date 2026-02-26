# LLM Benchmark FR — Benchmarks LLM Métier Français

> Évaluation comparative des LLM open-source sur des tâches métier françaises : juridique, finance, santé.

[![Made in France](https://img.shields.io/badge/Made%20in-France-blue)](https://exahia.com)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## Pourquoi ?

Les benchmarks standard (MMLU, HellaSwag, HumanEval) évaluent les LLM sur des tâches génériques en anglais. Ils ne reflètent **pas** la performance réelle sur des **tâches métier en français**.

Ce projet évalue les modèles open-source sur des cas d'usage concrets d'entreprise française : résumé juridique, extraction financière, synthèse médicale, rédaction administrative.

## Modèles Évalués

| Modèle | Paramètres | Éditeur | Type |
|--------|------------|---------|------|
| **Qwen 2.5** | 32B | Alibaba | Open-source |
| **Mistral Large** | 123B | Mistral AI | Open-source |
| **Llama 3.1** | 70B | Meta | Open-source |
| **DeepSeek V3** | 671B (MoE) | DeepSeek | Open-source |
| **Apriel Nemotron** | 49B | NVIDIA | Open-source |

## Résultats Q1 2026

### Résumé Juridique (contrats, jurisprudence)

| Modèle | Fidélité | Complétude | Français | Score Global |
|--------|----------|------------|----------|-------------|
| Mistral Large | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ | **92/100** |
| Qwen 2.5 32B | ⭐⭐⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐⭐⭐ | **86/100** |
| Llama 3.1 70B | ⭐⭐⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐⭐ | **82/100** |
| DeepSeek V3 | ⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ | ⭐⭐⭐ | **84/100** |
| Nemotron 49B | ⭐⭐⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐⭐⭐ | **87/100** |

### Extraction Financière (bilans, rapports annuels)

| Modèle | Précision | Structuration | Chiffres | Score Global |
|--------|-----------|---------------|----------|-------------|
| Qwen 2.5 32B | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ | **90/100** |
| Mistral Large | ⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐ | **89/100** |
| DeepSeek V3 | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ | **91/100** |
| Llama 3.1 70B | ⭐⭐⭐⭐ | ⭐⭐⭐ | ⭐⭐⭐⭐ | **81/100** |
| Nemotron 49B | ⭐⭐⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐⭐⭐ | **85/100** |

### Synthèse Médicale (comptes-rendus, dossiers patients)

| Modèle | Exactitude | Terminologie | Concision | Score Global |
|--------|------------|-------------|-----------|-------------|
| Mistral Large | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐ | **93/100** |
| Nemotron 49B | ⭐⭐⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ | **88/100** |
| Qwen 2.5 32B | ⭐⭐⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐⭐⭐ | **85/100** |
| DeepSeek V3 | ⭐⭐⭐⭐ | ⭐⭐⭐ | ⭐⭐⭐⭐ | **82/100** |
| Llama 3.1 70B | ⭐⭐⭐⭐ | ⭐⭐⭐ | ⭐⭐⭐ | **78/100** |

### Conclusions Clés

1. **Mistral Large** excelle sur les tâches nécessitant un français irréprochable (juridique, médical)
2. **Qwen 2.5 32B** offre le meilleur rapport performance/coût — idéal pour les tâches courantes
3. **DeepSeek V3** domine l'extraction structurée grâce à son architecture MoE
4. Pour **90% des tâches entreprise**, les modèles open-source rivalisent avec GPT-4
5. Le **français natif** de Mistral fait la différence sur les tâches à forte composante linguistique

## Méthodologie

### Protocole d'évaluation
- **Corpus** : 100+ documents par secteur (anonymisés)
- **Évaluateurs** : 3 experts métier par secteur + évaluation automatique
- **Métriques** : ROUGE-L, BERTScore, + évaluation humaine (fidélité, complétude, qualité du français)
- **Conditions** : Même prompt, température 0, inférence sur serveurs GPU OVHcloud

### Infrastructure de test
- GPU : Nvidia L40S (OVHcloud bare-metal, France)
- Quantization : FP16 (pas de quantization pour le benchmark)
- API compatible OpenAI

## Structure du Repo

```
llm-benchmark-fr/
├── README.md
├── benchmarks/
│   ├── juridique/README.md
│   ├── finance/README.md
│   └── sante/README.md
├── results/
│   └── 2026-Q1/summary.md
└── scripts/
    └── run_benchmark.py
```

## Lié à

Ce projet est développé par [Exahia](https://exahia.com), infrastructure IA souveraine B2B. Ces benchmarks guident notre sélection de modèles pour les déploiements entreprise.

## Licence

MIT — voir [LICENSE](LICENSE)
