from utils.config_handler import prompts_config
from utils.path_tool import get_abs_path
from utils.logger_handler import logger

def load_system_prompts():
    try:
        system_prompt_path = get_abs_path(prompts_config["main_prompt_path"])
    except KeyError as e:
        logger.error(f"[load_system_prompt]在yaml中没有main_prompt_path配置]")
        raise e

    try:
        return open(system_prompt_path, "r", encoding="utf-8").read()
    except Exception as e:
        logger.error(f"[load_system_prompts]解析系统提示词出错.{str(e)}")
        raise e

def load_rag_prompts():
    try:
        rag_prompt_path = get_abs_path(prompts_config["rag_summarize_prompt_path"])
    except KeyError as e:
        logger.error(f"[load_rag_prompts]在yaml中没有rag_prompt_path配置]")
        raise e

    try:
        return open(rag_prompt_path, "r", encoding="utf-8").read()
    except Exception as e:
        logger.error(f"[load_rag_prompts]解析agent提示词出错.{str(e)}")
        raise e


def load_rag_en_prompts():
    try:
        rag_en_prompt_path = get_abs_path(prompts_config["rag_summarize_en_prompt_path"])
    except KeyError as e:
        logger.error(f"[load_rag_en_prompts]在yaml中没有rag_summarize_en_prompt_path配置]")
        raise e

    try:
        return open(rag_en_prompt_path, "r", encoding="utf-8").read()
    except Exception as e:
        logger.error(f"[load_rag_en_prompts]解析英文rag提示词出错.{str(e)}")
        raise e

def load_rag_fallback_prompts():
    try:
        rag_fallback_path = get_abs_path(prompts_config["rag_fallback_prompt_path"])
    except KeyError as e:
        logger.error("[load_rag_fallback_prompts]在yaml中没有rag_fallback_prompt_path配置]")
        raise e

    try:
        return open(rag_fallback_path, "r", encoding="utf-8").read()
    except Exception as e:
        logger.error(f"[load_rag_fallback_prompts]解析fallback提示词出错.{str(e)}")
        raise e

def load_other_prompts(language: str = "Chinese"):
    try:
        if language == "English":
            other_prompt_path = get_abs_path(prompts_config["other_prompt_en_path"])
        else:
            other_prompt_path = get_abs_path(prompts_config["other_prompt_path"])
    except KeyError as e:
        logger.error(f"[load_other_prompts]在yaml中没有other_prompt_path配置]")
        raise e

    try:
        return open(other_prompt_path, "r", encoding="utf-8").read()
    except Exception as e:
        logger.error(f"[load_other_prompts]解析other提示词出错.{str(e)}")
        raise e

if __name__ == '__main__':
    print(load_system_prompts())