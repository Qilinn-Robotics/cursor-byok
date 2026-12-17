//! Encodes and decodes Connect protocol frames.
use bytes::{BufMut, Bytes, BytesMut};
use prost::{encoding, Message};
use serde::Serialize;

use crate::{Error, Result};

pub const END_STREAM_FLAG: u8 = 0x02;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConnectCode {
    Canceled,
    InvalidArgument,
    NotFound,
    Unavailable,
    Internal,
}

impl ConnectCode {
    fn as_str(self) -> &'static str {
        match self {
            Self::Canceled => "canceled",
            Self::InvalidArgument => "invalid_argument",
            Self::NotFound => "not_found",
            Self::Unavailable => "unavailable",
            Self::Internal => "internal",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct ConnectErrorDetail {
    #[serde(rename = "type")]
    pub type_name: String,
    pub value: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConnectStreamError {
    pub code: ConnectCode,
    pub message: String,
    pub details: Vec<ConnectErrorDetail>,
}

#[derive(Serialize)]
struct EndStreamResponse<'a> {
    error: WireError<'a>,
}

#[derive(Serialize)]
struct WireError<'a> {
    code: &'static str,
    #[serde(skip_serializing_if = "str::is_empty")]
    message: &'a str,
    #[serde(skip_serializing_if = "details_are_empty")]
    details: &'a [ConnectErrorDetail],
}

fn details_are_empty(details: &&[ConnectErrorDetail]) -> bool {
    details.is_empty()
}

pub fn encode_message<M: Message>(message: &M) -> Result<Bytes> {
    let len = message.encoded_len();
    let mut output = BytesMut::with_capacity(5 + len);
    output.put_u8(0);
    output.put_u32(len as u32);
    message.encode(&mut output)?;
    Ok(output.freeze())
}

pub fn encode_end_stream() -> Bytes {
    encode_end_stream_payload(b"{}")
}

pub fn encode_error_end_stream(error: &ConnectStreamError) -> Result<Bytes> {
    let payload = serde_json::to_vec(&EndStreamResponse {
        error: WireError {
            code: error.code.as_str(),
            message: &error.message,
            details: &error.details,
        },
    })?;
    Ok(encode_end_stream_payload(&payload))
}

fn encode_end_stream_payload(payload: &[u8]) -> Bytes {
    let mut output = BytesMut::with_capacity(5 + payload.len());
    output.put_u8(END_STREAM_FLAG);
    output.put_u32(payload.len() as u32);
    output.extend_from_slice(payload);
    output.freeze()
}

pub fn decode_unary<M: Message + Default>(body: &[u8]) -> Result<M> {
    if body.len() >= 5 {
        let flags = body[0];
        let length = u32::from_be_bytes([body[1], body[2], body[3], body[4]]) as usize;
        if flags & END_STREAM_FLAG == 0 && length == body.len() - 5 {
            return Ok(M::decode(&body[5..])?);
        }
    }
    Ok(M::decode(body)?)
}

pub(crate) fn rewrite_unary_field(body: &[u8], tag: u32, value: &[u8]) -> Result<Bytes> {
    if body.len() >= 5 {
        let flags = body[0];
        let length = u32::from_be_bytes(body[1..5].try_into().unwrap()) as usize;
        if flags & END_STREAM_FLAG == 0 && length == body.len() - 5 {
            let payload = replace_wire_field(&body[5..], &[tag], value)?;
            let length = u32::try_from(payload.len()).map_err(|_| {
                Error::Protocol("rewritten Connect frame exceeds size limit".into())
            })?;
            let mut frame = BytesMut::with_capacity(5 + payload.len());
            frame.put_u8(flags);
            frame.put_u32(length);
            frame.extend_from_slice(&payload);
            return Ok(frame.freeze());
        }
    }
    Ok(Bytes::from(replace_wire_field(body, &[tag], value)?))
}

/// Rewrites a nested length-delimited protobuf field without decoding unrelated fields.
/// Cursor can add fields to its messages independently of BYOK's local schema.
pub(crate) fn replace_wire_field(body: &[u8], path: &[u32], value: &[u8]) -> Result<Vec<u8>> {
    let Some((&target, rest)) = path.split_first() else {
        return Ok(value.to_vec());
    };
    let mut fields = body;
    let mut output = Vec::with_capacity(body.len());
    let mut replaced = false;
    while !fields.is_empty() {
        let start = fields;
        let (tag, wire_type) = encoding::decode_key(&mut fields)?;
        let data = fields;
        encoding::skip_field(wire_type, tag, &mut fields, Default::default())?;
        if tag == target && wire_type == encoding::WireType::LengthDelimited {
            let mut data = &data[..data.len() - fields.len()];
            encoding::decode_varint(&mut data)?;
            let replacement = replace_wire_field(data, rest, value)?;
            encoding::encode_key(tag, wire_type, &mut output);
            encoding::encode_varint(replacement.len() as u64, &mut output);
            output.extend_from_slice(&replacement);
            replaced = true;
        } else {
            output.extend_from_slice(&start[..start.len() - fields.len()]);
        }
    }
    if !replaced {
        return Err(Error::Protocol(format!(
            "missing protobuf field {target} while restoring subagent variant"
        )));
    }
    Ok(output)
}

pub fn decode_frames(mut body: &[u8]) -> Result<Vec<(u8, Bytes)>> {
    let mut frames = Vec::new();
    while !body.is_empty() {
        if body.len() < 5 {
            return Err(Error::Protocol("truncated Connect envelope".into()));
        }
        let flags = body[0];
        let length = u32::from_be_bytes([body[1], body[2], body[3], body[4]]) as usize;
        body = &body[5..];
        if body.len() < length {
            return Err(Error::Protocol("truncated Connect payload".into()));
        }
        frames.push((flags, Bytes::copy_from_slice(&body[..length])));
        body = &body[length..];
    }
    Ok(frames)
}
