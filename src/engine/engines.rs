//! [INPUT]: depends on `serde_json::{Map, Value}` and `std::fmt`
//! [OUTPUT]: exports `Field`, `Provider`, `PROVIDERS`, `ENGINE_FLAGS`, `DROPPED_FLAGS`, `OpenAIEngine`,
//!           `EngineConfig`, `by_flag`, `is_known_flag`, `is_dropped_flag`, and `resolve`
//! [POS]: provider registry and OpenAI-compatible endpoint resolver inside `engine/`,
//!        mirroring `engine-bridge/pdf2zh_bridge/engines.py`
//! [PROTOCOL]: Update this header on change, then check ../../README.md

use std::fmt;

use serde_json::{Map, Value, json};

// ============================================================================
// Provider Schema Definitions
// ============================================================================

/// One editable entry of a service's `[<flag>_detail]` table in `config.v3.toml`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Field {
    pub name: &'static str,
    pub label: &'static str,
    pub default: Option<&'static str>,
    pub choices: &'static [&'static str],
}

impl Field {
    const fn new(name: &'static str, label: &'static str) -> Self {
        Self {
            name,
            label,
            default: None,
            choices: &[],
        }
    }

    const fn with_default(name: &'static str, label: &'static str, default: &'static str) -> Self {
        Self {
            name,
            label,
            default: Some(default),
            choices: &[],
        }
    }

    const fn with_choices(
        name: &'static str,
        label: &'static str,
        choices: &'static [&'static str],
    ) -> Self {
        Self {
            name,
            label,
            default: None,
            choices,
        }
    }
}

/// Static descriptor for one OpenAI-compatible translation provider.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Provider {
    pub flag: &'static str,
    pub provider_type: &'static str,
    pub fields: &'static [Field],
    /// Prefix of its detail field names (e.g. `"deepseek"` for `"deepseek_model"`).
    pub prefix: &'static str,
    /// Fixed API base URL, or `None` when read from `<prefix>_base_url`.
    pub base_url: Option<&'static str>,
}

impl Provider {
    /// TOML detail table name for this provider (`<flag>_detail`).
    pub fn detail_key(&self) -> String {
        format!("{}_detail", self.flag)
    }
}

const OPENAI_FIELDS: &[Field] = &[
    Field::with_default("openai_model", "OpenAI model to use", "gpt-4o-mini"),
    Field::new("openai_base_url", "Base URL for OpenAI API"),
    Field::new("openai_api_key", "API key for OpenAI service"),
    Field::new("openai_timeout", "Timeout (seconds) for OpenAI service"),
    Field::new("openai_temperature", "Temperature for OpenAI service"),
    Field::new(
        "openai_reasoning_effort",
        "Reasoning effort for OpenAI service (minimal/low/medium/high)",
    ),
    Field::new("openai_enable_json_mode", "Enable JSON mode for OpenAI service"),
    // Historical pdf2zh-next spelling preserved so existing configs keep working.
    Field::new("openai_send_temprature", "Send temprature to OpenAI service"),
    Field::new(
        "openai_send_reasoning_effort",
        "Send reasoning effort to OpenAI service",
    ),
];

const ALIYUN_DASHSCOPE_FIELDS: &[Field] = &[
    Field::with_default(
        "aliyun_dashscope_model",
        "Aliyun DashScope model to use",
        "qwen-plus-latest",
    ),
    Field::with_default(
        "aliyun_dashscope_base_url",
        "Base URL for Aliyun DashScope API",
        "https://dashscope.aliyuncs.com/compatible-mode/v1",
    ),
    Field::new(
        "aliyun_dashscope_api_key",
        "API key for Aliyun DashScope service",
    ),
    Field::with_default(
        "aliyun_dashscope_timeout",
        "Timeout (seconds) for Aliyun DashScope service",
        "500",
    ),
    Field::with_default(
        "aliyun_dashscope_temperature",
        "Temperature for Aliyun DashScope service",
        "0.0",
    ),
    Field::new(
        "aliyun_dashscope_send_temperature",
        "Send temperature to Aliyun DashScope service",
    ),
    Field::new(
        "aliyun_dashscope_enable_json_mode",
        "Enable JSON mode for Aliyun DashScope service",
    ),
];

const DEEPSEEK_THINKING_CHOICES: &[&str] = &["enabled", "disabled"];
const DEEPSEEK_EFFORT_CHOICES: &[&str] = &["high", "max"];

const DEEPSEEK_FIELDS: &[Field] = &[
    Field::with_default("deepseek_model", "DeepSeek model to use", "deepseek-chat"),
    Field::new("deepseek_api_key", "API key for DeepSeek service"),
    Field::new(
        "deepseek_enable_json_mode",
        "Enable JSON mode for DeepSeek service",
    ),
    Field::with_choices(
        "deepseek_thinking_mode",
        "Thinking mode for DeepSeek v4 models (enabled/disabled)",
        DEEPSEEK_THINKING_CHOICES,
    ),
    Field::with_choices(
        "deepseek_reasoning_effort",
        "Reasoning effort for DeepSeek thinking mode (high/max)",
        DEEPSEEK_EFFORT_CHOICES,
    ),
];

const MODELSCOPE_FIELDS: &[Field] = &[
    Field::with_default(
        "modelscope_model",
        "ModelScope model to use",
        "Qwen/Qwen2.5-32B-Instruct",
    ),
    Field::new("modelscope_api_key", "API key for ModelScope service"),
    Field::new(
        "modelscope_enable_json_mode",
        "Enable JSON mode for ModelScope service",
    ),
];

const ZHIPU_FIELDS: &[Field] = &[
    Field::with_default("zhipu_model", "Zhipu model to use", "glm-4-flash"),
    Field::new("zhipu_api_key", "API key for Zhipu service"),
    Field::new(
        "zhipu_enable_json_mode",
        "Enable JSON mode for Zhipu service",
    ),
];

const GEMINI_FIELDS: &[Field] = &[
    Field::with_default("gemini_model", "Gemini model to use", "gemini-1.5-flash"),
    Field::new("gemini_api_key", "API key for Gemini service"),
    Field::new(
        "gemini_enable_json_mode",
        "Enable JSON mode for Gemini service",
    ),
];

const GROK_FIELDS: &[Field] = &[
    Field::with_default("grok_model", "Grok model to use", "grok-2-1212"),
    Field::new("grok_api_key", "API key for Grok service"),
    Field::new("grok_enable_json_mode", "Enable JSON mode for Grok service"),
];

const GROQ_FIELDS: &[Field] = &[
    Field::with_default(
        "groq_model",
        "Groq model to use",
        "llama-3-3-70b-versatile",
    ),
    Field::new("groq_api_key", "API key for Groq service"),
    Field::new("groq_enable_json_mode", "Enable JSON mode for Groq service"),
];

const OPENAI_COMPATIBLE_FIELDS: &[Field] = &[
    Field::with_default(
        "openai_compatible_model",
        "OpenAI Compatible model to use",
        "gpt-4o-mini",
    ),
    Field::new(
        "openai_compatible_base_url",
        "Base URL for OpenAI Compatible service",
    ),
    Field::new(
        "openai_compatible_api_key",
        "API key for OpenAI Compatible service",
    ),
    Field::new(
        "openai_compatible_timeout",
        "Timeout (seconds) for OpenAI Compatible service",
    ),
    Field::new(
        "openai_compatible_temperature",
        "Temperature for OpenAI Compatible service",
    ),
    Field::new(
        "openai_compatible_reasoning_effort",
        "Reasoning effort for OpenAI Compatible service (minimal/low/medium/high)",
    ),
    Field::new(
        "openai_compatible_send_temperature",
        "Send temperature to OpenAI Compatible service",
    ),
    Field::new(
        "openai_compatible_send_reasoning_effort",
        "Send reasoning effort to OpenAI Compatible service",
    ),
    Field::new(
        "openai_compatible_enable_json_mode",
        "Enable JSON mode for OpenAI Compatible service",
    ),
];

/// Supported providers in pdf2zh-next's exact precedence order (first enabled flag wins).
pub const PROVIDERS: &[Provider] = &[
    Provider {
        flag: "openai",
        provider_type: "OpenAI",
        fields: OPENAI_FIELDS,
        prefix: "openai",
        base_url: None,
    },
    Provider {
        flag: "aliyundashscope",
        provider_type: "AliyunDashScope",
        fields: ALIYUN_DASHSCOPE_FIELDS,
        prefix: "aliyun_dashscope",
        base_url: None,
    },
    Provider {
        flag: "deepseek",
        provider_type: "DeepSeek",
        fields: DEEPSEEK_FIELDS,
        prefix: "deepseek",
        base_url: Some("https://api.deepseek.com/v1"),
    },
    Provider {
        flag: "modelscope",
        provider_type: "ModelScope",
        fields: MODELSCOPE_FIELDS,
        prefix: "modelscope",
        base_url: Some("https://api-inference.modelscope.cn/v1"),
    },
    Provider {
        flag: "zhipu",
        provider_type: "Zhipu",
        fields: ZHIPU_FIELDS,
        prefix: "zhipu",
        base_url: Some("https://open.bigmodel.cn/api/paas/v4"),
    },
    Provider {
        flag: "gemini",
        provider_type: "Gemini",
        fields: GEMINI_FIELDS,
        prefix: "gemini",
        base_url: Some("https://generativelanguage.googleapis.com/v1beta/openai/"),
    },
    Provider {
        flag: "grok",
        provider_type: "Grok",
        fields: GROK_FIELDS,
        prefix: "grok",
        base_url: Some("https://api.x.ai/v1"),
    },
    Provider {
        flag: "groq",
        provider_type: "Groq",
        fields: GROQ_FIELDS,
        prefix: "groq",
        base_url: Some("https://api.groq.com/openai/v1"),
    },
    Provider {
        flag: "openaicompatible",
        provider_type: "OpenAICompatible",
        fields: OPENAI_COMPATIBLE_FIELDS,
        prefix: "openai_compatible",
        base_url: None,
    },
];

/// Accepted provider flags in precedence order.
pub const ENGINE_FLAGS: &[&str] = &[
    "openai",
    "aliyundashscope",
    "deepseek",
    "modelscope",
    "zhipu",
    "gemini",
    "grok",
    "groq",
    "openaicompatible",
];

/// Legacy pdf2zh-next provider flags that are no longer supported.
pub const DROPPED_FLAGS: &[&str] = &[
    "siliconflowfree",
    "google",
    "bing",
    "deepl",
    "ollama",
    "xinference",
    "azureopenai",
    "siliconflow",
    "tencentmechinetranslation",
    "azure",
    "anythingllm",
    "dify",
    "qwenmt",
    "claudecode",
    "clitranslator",
];

// ============================================================================
// Resolved Engine Configuration
// ============================================================================

/// Resolved OpenAI-compatible request endpoint and options.
#[derive(Clone, PartialEq)]
pub struct OpenAIEngine {
    pub model: String,
    pub api_key: String,
    pub base_url: Option<String>,
    pub timeout: Option<f64>,
    pub temperature: Option<f64>,
    pub reasoning_effort: Option<String>,
    pub enable_json_mode: bool,
    pub extra_body: Map<String, Value>,
}

/// Alias matching downstream terminology.
pub type EngineConfig = OpenAIEngine;

impl fmt::Debug for OpenAIEngine {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OpenAIEngine")
            .field("model", &self.model)
            .field("api_key", if self.api_key.is_empty() { &"" } else { &"[REDACTED]" })
            .field("base_url", &self.base_url)
            .field("timeout", &self.timeout)
            .field("temperature", &self.temperature)
            .field("reasoning_effort", &self.reasoning_effort)
            .field("enable_json_mode", &self.enable_json_mode)
            .field("extra_body", &self.extra_body)
            .finish()
    }
}

impl OpenAIEngine {
    /// Serializes engine fields excluding `api_key`, matching Python `asdict(engine)` in `output_key`.
    pub fn to_json_without_api_key(&self) -> Value {
        json!({
            "model": self.model,
            "base_url": self.base_url,
            "timeout": self.timeout,
            "temperature": self.temperature,
            "reasoning_effort": self.reasoning_effort,
            "enable_json_mode": self.enable_json_mode,
            "extra_body": Value::Object(self.extra_body.clone()),
        })
    }
}

// ============================================================================
// Lookup & Resolution Helpers
// ============================================================================

/// Looks up a supported provider by its TOML flag name.
pub fn by_flag(flag: &str) -> Option<&'static Provider> {
    PROVIDERS.iter().find(|p| p.flag == flag)
}

/// Returns `true` when `flag` names a supported provider.
pub fn is_known_flag(flag: &str) -> bool {
    by_flag(flag).is_some()
}

/// Returns `true` when `flag` names a dropped legacy pdf2zh-next provider.
pub fn is_dropped_flag(flag: &str) -> bool {
    DROPPED_FLAGS.contains(&flag)
}

/// Resolves a provider's `[<flag>_detail]` table into a validated `OpenAIEngine`.
pub fn resolve(provider: &Provider, detail: &Map<String, Value>) -> Result<OpenAIEngine, String> {
    let get = |suffix: &str| -> Option<Value> {
        let name = format!("{}_{}", provider.prefix, suffix);
        if let Some(val) = detail.get(&name) {
            return Some(val.clone());
        }
        provider
            .fields
            .iter()
            .find(|f| f.name == name)
            .and_then(|f| f.default)
            .map(|d| Value::String(d.to_string()))
    };

    let key = text_value(get("api_key").as_ref()).ok_or_else(|| {
        format!("{} API key is required", provider.provider_type)
    })?;
    let model = text_value(get("model").as_ref()).unwrap_or_default();
    let temperature_raw = text_value(get("temperature").as_ref());
    let effort = text_value(get("reasoning_effort").as_ref());

    // Preserve pdf2zh-next's historical typo for OpenAI's own field.
    let send_temperature_val = if provider.flag == "openai" {
        get("send_temprature")
    } else {
        get("send_temperature")
    };
    let send_temperature = is_truthy(send_temperature_val.as_ref());
    let mut send_effort = is_truthy(get("send_reasoning_effort").as_ref());

    let temperature = if send_temperature {
        let raw = temperature_raw
            .as_deref()
            .ok_or_else(|| "Temperature is required when send temperature is enabled".to_string())?;
        let parsed = raw
            .parse::<f64>()
            .map_err(|_| "Temperature must be a float".to_string())?;
        if !parsed.is_finite() {
            return Err("Temperature must be a float".to_string());
        }
        Some(parsed)
    } else {
        None
    };

    if send_effort && effort.is_none() {
        return Err("Reasoning effort is required when send reasoning effort is enabled".to_string());
    }

    let mut extra_body = Map::new();
    if provider.flag == "deepseek" {
        let thinking = text_value(get("thinking_mode").as_ref());
        if !matches!(thinking.as_deref(), None | Some("enabled") | Some("disabled")) {
            return Err("DeepSeek thinking mode must be enabled or disabled".to_string());
        }
        if !matches!(effort.as_deref(), None | Some("high") | Some("max")) {
            return Err("DeepSeek reasoning effort must be high or max".to_string());
        }
        // Only DeepSeek v4 models accept a thinking switch; effort is paired with enabled thinking.
        send_effort = false;
        if model.starts_with("deepseek-v4-")
            && let Some(mode) = thinking
        {
            extra_body.insert("thinking".to_string(), json!({ "type": mode }));
            send_effort = mode == "enabled" && effort.is_some();
        }
    }

    let base_url = provider
        .base_url
        .map(str::to_string)
        .or_else(|| normalize_url(get("base_url").as_ref()));
    let timeout = parse_positive(text_value(get("timeout").as_ref()).as_deref(), "Timeout")?;
    let enable_json_mode = is_truthy(get("enable_json_mode").as_ref());

    Ok(OpenAIEngine {
        model,
        api_key: key,
        base_url,
        timeout,
        temperature,
        reasoning_effort: if send_effort { effort } else { None },
        enable_json_mode,
        extra_body,
    })
}

fn text_value(value: Option<&Value>) -> Option<String> {
    match value {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) => {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                None
            } else {
                Some(trimmed.to_string())
            }
        }
        Some(Value::Bool(true)) => Some("True".to_string()),
        Some(Value::Bool(false)) => Some("False".to_string()),
        Some(Value::Number(n)) => Some(n.to_string()),
        Some(other) => {
            let s = other.to_string();
            let trimmed = s.trim();
            if trimmed.is_empty() {
                None
            } else {
                Some(trimmed.to_string())
            }
        }
    }
}

/// Strips a trailing `/chat/completions` suffix and slashes from a base URL.
pub fn normalize_url(value: Option<&Value>) -> Option<String> {
    let text = text_value(value)?;
    let trimmed = text.trim_end_matches('/');
    let stripped = trimmed.strip_suffix("/chat/completions").unwrap_or(trimmed);
    let cleaned = stripped.trim_end_matches('/');
    if cleaned.is_empty() {
        None
    } else {
        Some(cleaned.to_string())
    }
}

fn parse_positive(value: Option<&str>, what: &str) -> Result<Option<f64>, String> {
    let Some(raw) = value else {
        return Ok(None);
    };
    let parsed = raw
        .parse::<f64>()
        .map_err(|_| format!("{what} must be a float"))?;
    if !parsed.is_finite() || parsed <= 0.0 {
        return Err(format!("{what} must be greater than 0"));
    }
    Ok(Some(parsed))
}

/// Python-compatible truthiness check for JSON/TOML values.
pub(crate) fn is_truthy(value: Option<&Value>) -> bool {
    match value {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(Value::Number(n)) => n.as_f64().is_some_and(|v| v != 0.0),
        Some(Value::String(s)) => !s.is_empty(),
        Some(Value::Array(a)) => !a.is_empty(),
        Some(Value::Object(m)) => !m.is_empty(),
    }
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn provider_flags_match_providers_order() {
        let flags: Vec<&str> = PROVIDERS.iter().map(|p| p.flag).collect();
        assert_eq!(flags, ENGINE_FLAGS);
        assert_eq!(PROVIDERS.len(), 9);
        assert_eq!(DROPPED_FLAGS.len(), 15);
        assert!(is_known_flag("deepseek"));
        assert!(!is_known_flag("google"));
        assert!(is_dropped_flag("google"));
        assert!(!is_dropped_flag("deepseek"));
    }

    #[test]
    fn resolve_openai_strips_chat_completions_and_validates_temperature() {
        let provider = by_flag("openai").unwrap();
        let mut detail = Map::new();
        detail.insert("openai_api_key".into(), json!("sk-test-123"));
        detail.insert(
            "openai_base_url".into(),
            json!("https://example.com/v1/chat/completions/"),
        );
        detail.insert("openai_timeout".into(), json!("30.5"));
        detail.insert("openai_temperature".into(), json!("0.2"));
        detail.insert("openai_send_temprature".into(), json!(true));
        detail.insert("openai_reasoning_effort".into(), json!("low"));
        detail.insert("openai_send_reasoning_effort".into(), json!(true));
        detail.insert("openai_enable_json_mode".into(), json!(true));

        let engine = resolve(provider, &detail).unwrap();
        assert_eq!(engine.model, "gpt-4o-mini");
        assert_eq!(engine.api_key, "sk-test-123");
        assert_eq!(engine.base_url.as_deref(), Some("https://example.com/v1"));
        assert_eq!(engine.timeout, Some(30.5));
        assert_eq!(engine.temperature, Some(0.2));
        assert_eq!(engine.reasoning_effort.as_deref(), Some("low"));
        assert!(engine.enable_json_mode);
        assert!(engine.extra_body.is_empty());

        // Debug representation must never leak api_key.
        let dbg = format!("{engine:?}");
        assert!(!dbg.contains("sk-test-123"));
        assert!(dbg.contains("[REDACTED]"));
    }

    #[test]
    fn resolve_deepseek_v4_thinking_and_validation() {
        let provider = by_flag("deepseek").unwrap();
        let mut detail = Map::new();
        detail.insert("deepseek_api_key".into(), json!("sk-ds"));
        detail.insert("deepseek_model".into(), json!("deepseek-v4-chat"));
        detail.insert("deepseek_thinking_mode".into(), json!("enabled"));
        detail.insert("deepseek_reasoning_effort".into(), json!("high"));

        let engine = resolve(provider, &detail).unwrap();
        assert_eq!(engine.base_url.as_deref(), Some("https://api.deepseek.com/v1"));
        assert_eq!(engine.reasoning_effort.as_deref(), Some("high"));
        assert_eq!(engine.extra_body.get("thinking"), Some(&json!({"type": "enabled"})));

        // Non-v4 model ignores thinking switch and reasoning effort.
        detail.insert("deepseek_model".into(), json!("deepseek-chat"));
        let non_v4 = resolve(provider, &detail).unwrap();
        assert!(non_v4.extra_body.is_empty());
        assert_eq!(non_v4.reasoning_effort, None);

        // Invalid thinking mode errors.
        detail.insert("deepseek_thinking_mode".into(), json!("maybe"));
        assert!(resolve(provider, &detail).is_err());
    }

    #[test]
    fn resolve_rejects_missing_key_and_non_finite_numbers() {
        let provider = by_flag("openai").unwrap();
        assert!(resolve(provider, &Map::new()).is_err());

        let mut detail = Map::new();
        detail.insert("openai_api_key".into(), json!("sk-1"));
        detail.insert("openai_timeout".into(), json!("0"));
        assert!(resolve(provider, &detail).is_err());

        detail.insert("openai_timeout".into(), json!("NaN"));
        assert!(resolve(provider, &detail).is_err());

        detail.insert("openai_timeout".into(), json!("inf"));
        assert!(resolve(provider, &detail).is_err());

        detail.remove("openai_timeout");
        detail.insert("openai_send_temprature".into(), json!(true));
        detail.insert("openai_temperature".into(), json!("inf"));
        assert!(resolve(provider, &detail).is_err());
    }

    #[test]
    fn resolve_aliyun_dashscope_applies_defaults() {
        let provider = by_flag("aliyundashscope").unwrap();
        let mut detail = Map::new();
        detail.insert("aliyun_dashscope_api_key".into(), json!("sk-ali"));
        detail.insert("aliyun_dashscope_send_temperature".into(), json!(true));

        let engine = resolve(provider, &detail).unwrap();
        assert_eq!(engine.model, "qwen-plus-latest");
        assert_eq!(
            engine.base_url.as_deref(),
            Some("https://dashscope.aliyuncs.com/compatible-mode/v1")
        );
        assert_eq!(engine.timeout, Some(500.0));
        assert_eq!(engine.temperature, Some(0.0));
    }
}
