                                        
from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Protocol, runtime_checkable
import os
import time

                             
                           
                             

ChatMessage = Dict[str, str]                                                           

@runtime_checkable
class LLMClient(Protocol):
    def chat(self, messages: List[ChatMessage], temperature: float = 0.2, max_tokens: int = 512) -> Dict[str, Any]:
        """
        Return:
          {
            "text": "<assistant text>",
            "usage": {
                "prompt_tokens": int,
                "completion_tokens": int,
                "total_tokens": int
            },
            # (optional) "raw": <provider-specific object>
          }
        """
        ...

@dataclass
class LLMConfig:
    provider: str                                                   
    model: str                                                                         
    api_key_env: str = "OPENAI_API_KEY"                                
    base_url: Optional[str] = None                                                      
    adapter_dir: Optional[str] = None                      
    dtype: str = "bfloat16"                                                                    
    temperature: float = 0.2
    max_tokens: int = 512
    timeout_s: int = 60
    max_retries: int = 3
    backoff_s: float = 1.2
    supports_thinking: bool = True


                             
                                          
                             

try:
    from openai import OpenAI
except Exception as _e:
    OpenAI = None                  
class _OpenAIChatClient(LLMClient):

    def __init__(self, cfg: LLMConfig):
        if OpenAI is None:
            raise ImportError("Missing dependency 'openai'. Please `pip install openai` first.")

                                                          
        api_key: Optional[str] = getattr(cfg, "api_key", None)
        self._keys: List[str] = []
        if api_key and isinstance(api_key, str) and api_key.strip():
            self.api_key = api_key.strip()
            self._keys = [self.api_key]
        else:
            if not cfg.api_key_env:
                raise EnvironmentError("Missing 'api_key' or 'api_key_env' in LLM config.")
            env_val = os.environ.get(cfg.api_key_env)
            extra_keys = [os.environ.get(f"{cfg.api_key_env}_{i}") for i in range(1, 10)]
            keys = [k.strip() for k in ([env_val] + extra_keys) if k and k.strip()]
            if not keys:
                raise EnvironmentError(
                    f"Missing API key in env var '{cfg.api_key_env}' (or '{cfg.api_key_env}_1..9'). "
                    "Set it before running."
                )
            self._keys = keys
            self.api_key = keys[0]

                      
        self.base_url: str = (cfg.base_url or "https://api.deepseek.com").rstrip("/")
        self.model: str = cfg.model
        self.default_temperature: float = float(getattr(cfg, "temperature", 0.2) or 0.2)
        self.default_max_tokens: int = int(getattr(cfg, "max_tokens", 512) or 512)
        self.timeout_s: float = float(getattr(cfg, "timeout_s", 60) or 60)
        self.max_retries: int = int(getattr(cfg, "max_retries", 3) or 3)
        self.backoff_s: float = float(getattr(cfg, "backoff_s", 1.2) or 1.2)
        self.supports_thinking: bool = bool(getattr(cfg, "supports_thinking", True))

                                  
        self._clients = [OpenAI(api_key=k, base_url=self.base_url) for k in self._keys]
        self._ki = 0
        self.client = self._clients[0]
        if len(self._clients) > 1:
            print(f"[llm] {len(self._clients)} API keys in rotation for {self.base_url}")

    def _next_client(self):
        self._ki = (self._ki + 1) % len(self._clients)
        self.client = self._clients[self._ki]
        return self.client

                              
    @staticmethod
    def _coerce_messages(messages: List[Dict[str, Any]]) -> List[Dict[str, str]]:
        fixed: List[Dict[str, str]] = []
        for m in messages:
            role = str(m.get("role", "user"))
            content = m.get("content", "")
                                              
            if not isinstance(content, str):
                content = str(content)
            fixed.append({"role": role, "content": content})
        return fixed

    def chat(
        self,
        messages: List[Dict[str, Any]],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        msgs = self._coerce_messages(messages)
        temp = self._pick(temperature, self.default_temperature)
        mtok = self._pick(max_tokens, self.default_max_tokens)

        #   thinking: True/False -> extra_body={"thinking":{"type":"enabled"/"disabled"}}
        #   reasoning_effort: "low"|"medium"|"high"
        extra: Dict[str, Any] = {}
        if self.supports_thinking:
            thinking = kwargs.get("thinking", None)
            if thinking is not None:
                extra["extra_body"] = {"thinking": {"type": "enabled" if thinking else "disabled"}}
            if kwargs.get("extra_body") is not None:
                extra["extra_body"] = kwargs["extra_body"]
            if kwargs.get("reasoning_effort") is not None:
                extra["reasoning_effort"] = kwargs["reasoning_effort"]

        last_err: Optional[Exception] = None
        for attempt in range(1, self.max_retries + 1):
            try:


                resp = self.client.chat.completions.create(
                    model=self.model,
                    messages=msgs,
                    temperature=float(temp),
                    max_tokens=int(mtok),
                    stream=False,

                    **({"timeout": self.timeout_s} if "timeout" in self.client.__dict__ else {}),
                    **extra,
                )

                      
                text = ""
                if getattr(resp, "choices", None):
                    choice0 = resp.choices[0]
                                                    
                    msg = getattr(choice0, "message", None)
                    if msg is not None:
                        text = getattr(msg, "content", "") or ""
                    else:
                                                 
                        text = getattr(choice0, "text", "") or ""

                usage = getattr(resp, "usage", None)
                if usage is not None:
                    u = {
                        "prompt_tokens": int(getattr(usage, "prompt_tokens", 0) or 0),
                        "completion_tokens": int(getattr(usage, "completion_tokens", 0) or 0),
                        "total_tokens": int(getattr(usage, "total_tokens", 0) or 0),
                    }
                else:
                                     
                    u = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

                return {"text": text, "usage": u}

            except Exception as e:
                last_err = e
                if attempt >= self.max_retries:
                    break
                self._next_client()
                msg = str(e).lower()
                rate_limited = ("429" in msg or "rate" in msg or "concurren" in msg
                                or "frequen" in msg or "quota" in msg)
                time.sleep(0.2 if (rate_limited and len(self._clients) > 1)
                           else self.backoff_s * attempt)

                       
        raise RuntimeError(f"OpenAI-compatible chat failed after {self.max_retries} retries: {last_err}")

                   
    @staticmethod
    def _pick(x: Optional[Any], default: Any) -> Any:
        return default if x is None else x

                             
                                 
                             

class _LocalPEFTLLMClient(LLMClient):
    """
    Wraps LocalPEFTClient (base + PEFT adapter) as an LLMClient.
    """
    def __init__(self, cfg: LLMConfig):
        if not cfg.adapter_dir:
            raise ValueError("For provider 'peft_local', llm.adapter_dir must be set to a trained adapter path.")
        try:
            from metaact.utils.local_peft_client import LocalPEFTClient
        except Exception as e:
            raise RuntimeError("Missing LocalPEFTClient. Ensure 'metaact/utils/local_peft_client.py' exists "
                               "and required packages (transformers, peft, torch) are installed.") from e
        self._client = LocalPEFTClient(base_model=cfg.model, adapter_dir=cfg.adapter_dir, dtype=cfg.dtype)
        self._temperature = cfg.temperature
        self._max_tokens = cfg.max_tokens

    def chat(self, messages: List[ChatMessage], temperature: float = 0.2, max_tokens: int = 512) -> Dict[str, Any]:
        temp = temperature if temperature is not None else self._temperature
        mxtok = max_tokens if max_tokens is not None else self._max_tokens
        out = self._client.chat(messages, temperature=float(temp), max_tokens=int(mxtok))
        return {"text": out["text"], "usage": out.get("usage", {}), "raw": None}


                             
         
                             

def _cfg_from_dict(cfg: Dict[str, Any]) -> LLMConfig:
    llm = cfg.get("llm", {})
    if not llm:
        raise ValueError("Missing 'llm' section in config.")
    return LLMConfig(
        provider=str(llm.get("provider", "")).strip(),
        model=str(llm.get("model", "")).strip(),
        api_key_env=str(llm.get("api_key_env", "OPENAI_API_KEY")),
        base_url=llm.get("base_url"),
        adapter_dir=llm.get("adapter_dir"),
        dtype=str(llm.get("dtype", "bfloat16")),
        temperature=float(llm.get("temperature", 0.2)),
        max_tokens=int(llm.get("max_tokens", 512)),
        timeout_s=int(llm.get("timeout_s", 60)),
        max_retries=int(llm.get("max_retries", 3)),
        backoff_s=float(llm.get("backoff_s", 1.2)),
        supports_thinking=bool(llm.get("supports_thinking", True)),
    )

def build_llm_from_cfg(cfg: Dict[str, Any]) -> LLMClient:
    """
    Build an LLM client from a unified config dict (configs/default.yaml -> llm:*).
    Strict mode: raises on missing deps or invalid config; no silent fallbacks.
    """
    llmcfg = _cfg_from_dict(cfg)
    if not llmcfg.provider:
        raise ValueError("llm.provider must be specified: 'openai' | 'vllm' | 'peft_local'")
    if not llmcfg.model:
        raise ValueError("llm.model must be specified.")

    provider = llmcfg.provider.lower()
    if provider == "openai":
                                                     
        return _OpenAIChatClient(llmcfg)
    elif provider == "vllm":
                                                                     
        return _OpenAIChatClient(llmcfg)
    elif provider == "peft_local":
                                             
        return _LocalPEFTLLMClient(llmcfg)
    else:
        raise ValueError(f"Unknown llm.provider '{llmcfg.provider}'. Expected 'openai' | 'vllm' | 'peft_local'.")


                             
                         
                             

def render_system_user(system: str, user: str) -> List[ChatMessage]:
    """
    Convenience for simple 2-turn prompts.
    """
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]
