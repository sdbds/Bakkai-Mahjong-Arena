#![forbid(unsafe_code)]

pub mod bkr;
pub mod duel;
pub mod holojong;
pub mod journal;
pub mod legacy_replay;
pub mod mjai;
pub mod riichicity;
pub mod stats;
pub mod tenhou;
pub mod unified;

pub use bkr::{
    BKR_FOOTER_BYTES, BKR_HEADER_BYTES, BKR_MAGIC, BkrDocument, BkrFooterSeal, BkrHeader, BkrKyoku,
    BkrRecorder, BkrRecorderConfig, BkrStatus, BkrTableState, CommittedSeatInput, DrawReason,
    EventOpcode, EventWord32, KYOKU_KEYFRAME_BYTES, KyokuKeyframe, KyokuSettlement,
    SETTLEMENT_DRAW_BYTES, SETTLEMENT_WIN_BYTES, SIDECAR_FRAME_BYTES, SettlementDraw,
    SettlementWin, SidecarFrame, TenhouGoType, TenhouRoomTier, bkr_to_mjai, mjai_to_bkr,
    parse_tenhou_go_type, read_bkr_file, sidecar_frames_to_raw_bytes, tenhou_xml_to_bkr,
    tenhou_xml_to_bkr_direct, tenhou_xml_to_bkr_sanma_hanchan_aka,
    tenhou_xml_to_bkr_sanma_hanchan_aka as xml_to_bkr_sanma_hanchan_aka, write_bkr_file,
};

pub use holojong::{
    HolojongReplay, MAX_UNCOMPRESSED_REC_BYTES, extract_holojong_players, holojong_rec_to_bkr,
    holojong_rec_to_mjai, is_holojong_rec, lz4_block_decompress,
};
pub use journal::{JournalDocument, JournalStatus, JournalWriter, read_journal};
pub use mjai::{
    deal_fingerprint, mask_events_for_seat, parse_mjai_jsonl, read_mjai_file, split_kyokus,
    validate_mjai_game, write_mjai_jsonl,
};
pub use riichicity::{
    RiichiCityReplay, is_riichicity_json, riichicity_json_to_bkr, riichicity_json_to_mjai,
    zxid_to_mjai,
};
pub use tenhou::{TenhouArchiveGame, parse_tenhou_archive_line, tenhou_xml_to_mjai};
pub use unified::{
    ReplayFormat, convert_replay_to_bkr, convert_replay_to_mjai, detect_replay_format,
};
