"""Quantize a causal LM with AutoQuant (GPTQ / GPTAQ / RTN, with optional ReQuant)."""

from transformers import AutoModelForCausalLM, AutoTokenizer

from auto_quant import (
    AutoQuant,
    CalibrationConfig,
    GPTAQConfig,
    GPTQConfig,
    RotationConfig,
    RTNConfig,
)


def main() -> None:
    model_name_or_path = "path/to/model"
    model = AutoModelForCausalLM.from_pretrained(
        model_name_or_path, torch_dtype="auto", trust_remote_code=True
    )
    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, trust_remote_code=True)

    # Pick any of the five combinations:
    #   GPTQConfig(bits=4)                      -> GPTQ
    #   GPTQConfig(bits=4, use_requant=True)    -> GPTQ + ReQuant
    #   GPTAQConfig(bits=4)                     -> GPTAQ
    #   GPTAQConfig(bits=4, use_requant=True)   -> GPTAQ + ReQuant
    #   RTNConfig(bits=4, use_requant=True)     -> RTN + ReQuant
    config = GPTAQConfig(bits=4, sym=True, use_requant=True, alpha=0.25)
    # Add QuaRot/SpinQuant-style Hadamard rotation (ROTATE=1 in the ablation script):
    #   config.rotation = RotationConfig(enabled=True, mode="hadamard")

    quant = AutoQuant(
        model,
        quant_config=config,
        calibration_config=CalibrationConfig(nsamples=128, seqlen=2048),
        tokenizer=tokenizer,  # builds wikitext-2 calibration automatically
        # calib_data=[ids_tensor, ...],  # or pass your own pre-tokenized samples
        device="cuda:0",
    )
    quantizers = quant.quantize()
    print(f"Quantized {len(quantizers)} linear layers.")


if __name__ == "__main__":
    main()
