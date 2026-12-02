//! Domain error types for `arena-lut` and `arena-engine`.

#[derive(Debug, thiserror::Error)]
pub enum ArenaError {
    /// Parse error for tile strings or hand strings.
    #[error("Parse error on '{input}': {message}")]
    Parse { input: String, message: String },
    /// Validation error for action construction or encoding.
    #[error("Invalid action: {message}")]
    InvalidAction { message: String },
    /// Game state inconsistency (e.g. replay desync).
    #[error("Invalid state: {message}")]
    InvalidState { message: String },
    /// Serialization or deserialization failure.
    #[error("Serialization error: {message}")]
    Serialization { message: String },
}

pub type ArenaResult<T> = Result<T, ArenaError>;

/// Backwards-compatible type aliases for internal refactoring clarity.
pub type RiichiError = ArenaError;
pub type RiichiResult<T> = ArenaResult<T>;
