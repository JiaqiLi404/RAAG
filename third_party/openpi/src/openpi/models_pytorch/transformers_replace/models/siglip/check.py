import transformers

def check_whether_transformers_replace_is_installed_correctly():
    try:
        from transformers.models.gemma.modeling_gemma import GemmaRMSNorm
        from transformers.models.siglip import check, modeling_siglip
    except ImportError:
        return False

    return (
        check is not None
        and modeling_siglip is not None
        and "cond" in GemmaRMSNorm.forward.__code__.co_varnames
    )
