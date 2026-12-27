"""Llama architectures and optional LoRA adapters for C4."""

# Hidden size, intermediate size, layers, heads, RMSNorm epsilon, tied embeddings.
MODEL_SIZES = {
    "llama_60M": (512, 2048, 10, 8, 1e-5, True),
    "llama_130M": (768, 2048, 12, 12, 1e-6, False),
    "llama_250M": (768, 2560, 24, 16, 1e-6, False),
}


def build_llama_config(model_name, vocab_size, seq_len):
    from transformers import LlamaConfig

    hidden, intermediate, layers, heads, eps, tied = MODEL_SIZES[model_name]
    return LlamaConfig(
        vocab_size=vocab_size,
        hidden_size=hidden,
        intermediate_size=intermediate,
        num_hidden_layers=layers,
        num_attention_heads=heads,
        num_key_value_heads=heads,
        max_position_embeddings=seq_len,
        rms_norm_eps=eps,
        rope_theta=10000.0,
        attention_bias=False,
        tie_word_embeddings=tied,
        use_cache=False,
    )


def build_llama_model(config):
    from transformers import LlamaForCausalLM

    return LlamaForCausalLM(config)


def apply_lora(model, rank):
    from peft import LoraConfig, TaskType, get_peft_model

    target_modules = ["q_proj", "k_proj", "v_proj", "up_proj", "down_proj", "gate_proj", "o_proj"]
    peft_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        inference_mode=False,
        r=rank,
        lora_alpha=rank,
        lora_dropout=0.1,
        target_modules=target_modules,
        modules_to_save=None,
        bias="none",
    )
    return get_peft_model(model, peft_config)
