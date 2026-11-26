use crate::common::request::{ActiveRequest, Request};
use crate::common::Time;

use super::{DecodingStrategy, RequestDefinition, SessionInput, TextGenerationProgress};

/// Text-in, autoregressive-token-out request definition.
#[derive(Clone, Debug, PartialEq)]
pub struct TextGenerationDefinition {
    pub prompt_tokens: u32,
    pub target_output_tokens: u32,
    pub session: SessionInput,
    pub decoding: DecodingStrategy,
}

impl RequestDefinition for TextGenerationDefinition {
    type Progress = TextGenerationProgress;

    fn initial_progress(&self) -> Self::Progress {
        TextGenerationProgress::default()
    }

    fn is_complete(&self, progress: &Self::Progress) -> bool {
        progress.output_tokens_emitted >= self.target_output_tokens
    }
}

pub type TextGenerationRequest = Request<TextGenerationDefinition>;

impl ActiveRequest<TextGenerationDefinition> {
    pub fn is_prefill(&self) -> bool {
        self.progress.prefill_tokens_processed < self.request.definition.prompt_tokens
    }

    pub fn record_first_token(&mut self, now: Time, log_tokens: bool) {
        self.progress.output_tokens_emitted = 1;
        self.telemetry.first_output_time = Some(now);
        self.telemetry.last_output_time = Some(now);
        self.lifecycle.completed = self.is_complete();
        if log_tokens {
            self.telemetry
                .output_times
                .reserve_exact(self.request.definition.target_output_tokens as usize);
            self.telemetry.output_times.push(now);
        }
    }

    /// PD: the decode side takes over a handed-off request — its KV pull has
    /// landed and it enters decode. The client sees the prefill's first token
    /// only now, because it streams from the decode (vLLM's disaggregated proxy
    /// discards the prefill's output; SGLang's decode emits the token the
    /// prefill sent along). So the first-token time moves here: TTFT includes
    /// the prefill-to-decode gap and TPOT does not. The prefill end stays in
    /// the stage log as the start of `pending:kv_pull`.
    pub fn record_decode_takeover(&mut self, now: Time) {
        debug_assert_eq!(
            self.progress.output_tokens_emitted, 1,
            "a decode takes over after the prefill's first token"
        );
        self.telemetry.first_output_time = Some(now);
        self.telemetry.last_output_time = Some(now);
        if let Some(first) = self.telemetry.output_times.first_mut() {
            *first = now;
        }
    }

    pub fn record_token(&mut self, now: Time, log_tokens: bool) {
        self.progress.output_tokens_emitted += 1;
        self.telemetry.last_output_time = Some(now);
        if log_tokens {
            self.telemetry.output_times.push(now);
        }
        if self.is_complete() {
            self.lifecycle.completed = true;
        }
    }
}
