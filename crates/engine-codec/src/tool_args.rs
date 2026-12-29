use std::collections::HashMap;
use std::fmt;

use serde::Deserialize;
use serde::de::{Deserializer, MapAccess, Visitor};
use serde_json::Value;
use serde_json::value::RawValue;

use crate::error::CodecError;
use crate::openai::ToolDefinition;

/// Tool call arguments in the order the model wrote them, each value as its exact JSON text.
///
/// Both matter when a call is sent back as history: only identical text gives identical tokens,
/// and so a prefix cache hit.
#[derive(Debug, Default)]
pub(crate) struct OrderedArgs(pub(crate) Vec<(String, Box<RawValue>)>);

impl OrderedArgs {
    pub(crate) fn insert(&mut self, key: String, value: Box<RawValue>) {
        match self.0.iter_mut().find(|(k, _)| *k == key) {
            Some(slot) => slot.1 = value,
            None => self.0.push((key, value)),
        }
    }

    pub(crate) fn to_json(&self) -> Result<String, CodecError> {
        let mut out = String::from("{");
        for (key, value) in &self.0 {
            if out.len() > 1 {
                out.push(',');
            }
            out.push_str(&serde_json::to_string(key)?);
            out.push(':');
            out.push_str(value.get());
        }
        out.push('}');
        Ok(out)
    }
}

impl<'de> Deserialize<'de> for OrderedArgs {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct ArgsVisitor;
        impl<'de> Visitor<'de> for ArgsVisitor {
            type Value = OrderedArgs;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a json object")
            }

            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<OrderedArgs, A::Error> {
                let mut args = OrderedArgs::default();
                while let Some((key, value)) = map.next_entry()? {
                    args.insert(key, value);
                }
                Ok(args)
            }
        }
        deserializer.deserialize_map(ArgsVisitor)
    }
}

/// What a tool's JSON schema says about one parameter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ParamKind {
    string: bool,
    null: bool,
    other: bool,
}

/// Parameter types of the tools offered in a request.
///
/// The model writes arguments as bare text, so 42 can be a number or the string "42". Only the
/// schema can tell them apart.
#[derive(Debug, Clone, Default)]
pub struct ToolSchemas {
    params: HashMap<String, HashMap<String, ParamKind>>,
}

impl ToolSchemas {
    pub fn new(tools: &[ToolDefinition]) -> Self {
        let mut params = HashMap::new();
        for tool in tools {
            let properties = tool
                .function
                .parameters
                .as_ref()
                .and_then(|p| p.get("properties"))
                .and_then(Value::as_object);
            let kinds = properties
                .into_iter()
                .flatten()
                .filter_map(|(name, schema)| Some((name.clone(), param_kind(schema)?)))
                .collect();
            params.insert(tool.function.name.clone(), kinds);
        }
        Self { params }
    }

    pub(crate) fn convert(&self, tool: &str, param: &str, raw: &str) -> Option<Box<RawValue>> {
        let kind = self.params.get(tool).and_then(|p| p.get(param)).copied();
        let trimmed = raw.trim();
        let parsed = serde_json::from_str::<Value>(trimmed).ok();
        let is_json = match (kind, &parsed) {
            (_, None | Some(Value::String(_))) => false,
            (Some(kind), Some(Value::Null)) => kind.null || !kind.string,
            (Some(kind), Some(_)) => kind.other || !kind.string,
            (None, Some(_)) => true,
        };
        let text = if is_json {
            trimmed.to_owned()
        } else {
            serde_json::to_string(raw).ok()?
        };
        RawValue::from_string(text).ok()
    }
}

/// None when the schema does not name any type, for example a bare $ref.
fn param_kind(schema: &Value) -> Option<ParamKind> {
    let mut kind = ParamKind {
        string: false,
        null: false,
        other: false,
    };
    let mut add = |name: &str| match name {
        "string" => kind.string = true,
        "null" => kind.null = true,
        _ => kind.other = true,
    };
    match schema.get("type") {
        Some(Value::String(name)) => add(name),
        Some(Value::Array(names)) => names.iter().filter_map(Value::as_str).for_each(add),
        _ => {
            if let Some(values) = schema.get("enum").and_then(Value::as_array) {
                for value in values {
                    add(match value {
                        Value::String(_) => "string",
                        Value::Null => "null",
                        _ => "other",
                    });
                }
            }
            for variant in ["anyOf", "oneOf"]
                .iter()
                .filter_map(|key| schema.get(*key).and_then(Value::as_array))
                .flatten()
            {
                let inner = param_kind(variant)?;
                kind.string |= inner.string;
                kind.null |= inner.null;
                kind.other |= inner.other;
            }
        }
    }
    (kind.string || kind.null || kind.other).then_some(kind)
}
