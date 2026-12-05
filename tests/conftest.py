import pytest

from scholaragent.tools import FakeTools

PAPERS = [
    {"id": "arxiv:1", "title": "LoRA: Low-Rank Adaptation of Large Language Models",
     "authors": ["Edward Hu", "Yelong Shen"], "year": 2021, "url": "https://arxiv.org/abs/2106.09685",
     "pdf_url": "pdf-lora", "citation_count": 9000,
     "abstract": "Low-rank adaptation freezes pretrained weights and injects trainable low-rank matrices."},
    {"id": "arxiv:2", "title": "QLoRA: Efficient Finetuning of Quantized Language Models",
     "authors": ["Tim Dettmers"], "year": 2023, "url": "https://arxiv.org/abs/2305.14314",
     "pdf_url": None, "citation_count": 3000,
     "abstract": "QLoRA finetunes 4-bit quantized language models with low-rank adapters on a single GPU."},
    {"id": "arxiv:3", "title": "Parameter-Efficient Transfer Learning for NLP",
     "authors": ["Neil Houlsby"], "year": 2019, "url": "https://arxiv.org/abs/1902.00751",
     "pdf_url": None, "citation_count": 4000,
     "abstract": "Adapter modules add few trainable parameters per task while the pretrained network stays fixed."},
]

FULL_TEXTS = {
    "pdf-lora": [
        "LoRA freezes the pretrained model weights and injects trainable rank decomposition matrices "
        "into each layer of the Transformer architecture, greatly reducing the number of trainable parameters.",
        "Compared to fine-tuning GPT-3 175B with Adam, LoRA reduces trainable parameters by 10,000 times "
        "and GPU memory requirement by 3 times, with no additional inference latency.",
    ]
}


@pytest.fixture
def tools():
    return FakeTools(PAPERS, references={"arxiv:1": ["arxiv:3"]}, full_texts=FULL_TEXTS)
