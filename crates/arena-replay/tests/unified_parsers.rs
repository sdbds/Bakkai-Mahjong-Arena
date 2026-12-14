use arena_replay::{
    BkrRecorderConfig, ReplayFormat, convert_replay_to_bkr, convert_replay_to_mjai,
    detect_replay_format, extract_holojong_players, holojong_rec_to_mjai, is_holojong_rec,
    is_riichicity_json, riichicity_json_to_mjai, zxid_to_mjai,
};
use serde_json::json;

/// Minimal MessagePack encoder for test fixtures.
fn mp_nil(out: &mut Vec<u8>) {
    out.push(0xC0);
}
fn mp_bool(out: &mut Vec<u8>, v: bool) {
    out.push(if v { 0xC3 } else { 0xC2 });
}
fn mp_int(out: &mut Vec<u8>, v: i64) {
    if (0..=127).contains(&v) {
        out.push(v as u8);
    } else if (-32..0).contains(&v) {
        out.push(v as i8 as u8);
    } else if (i32::MIN as i64..=i32::MAX as i64).contains(&v) {
        out.push(0xD2);
        out.extend_from_slice(&(v as i32).to_be_bytes());
    } else {
        out.push(0xD3);
        out.extend_from_slice(&v.to_be_bytes());
    }
}
fn mp_str(out: &mut Vec<u8>, s: &str) {
    let b = s.as_bytes();
    if b.len() <= 31 {
        out.push(0xA0 | (b.len() as u8));
    } else {
        out.push(0xD9);
        out.push(b.len() as u8);
    }
    out.extend_from_slice(b);
}
fn mp_array_hdr(out: &mut Vec<u8>, len: usize) {
    if len <= 15 {
        out.push(0x90 | (len as u8));
    } else {
        out.push(0xDC);
        out.extend_from_slice(&(len as u16).to_be_bytes());
    }
}
fn mp_map_hdr(out: &mut Vec<u8>, len: usize) {
    if len <= 15 {
        out.push(0x80 | (len as u8));
    } else {
        out.push(0xDE);
        out.extend_from_slice(&(len as u16).to_be_bytes());
    }
}

/// Encode raw bytes as a single literal-only LZ4 block wrapped in MessagePack ExtType(99).
fn wrap_lz4_ext99(plain: &[u8]) -> Vec<u8> {
    let mut lz4 = Vec::new();
    let mut rem = plain;
    while !rem.is_empty() {
        let chunk = rem.len().min(65535);
        if chunk < 15 {
            lz4.push((chunk as u8) << 4);
        } else {
            lz4.push(0xF0);
            let mut extra = chunk - 15;
            while extra >= 255 {
                lz4.push(255);
                extra -= 255;
            }
            lz4.push(extra as u8);
        }
        lz4.extend_from_slice(&rem[..chunk]);
        rem = &rem[chunk..];
    }

    let mut ext_payload = Vec::new();
    mp_int(&mut ext_payload, plain.len() as i64);
    ext_payload.extend_from_slice(&lz4);

    let mut out = Vec::new();
    if ext_payload.len() <= 255 {
        out.push(0xC7);
        out.push(ext_payload.len() as u8);
    } else {
        out.push(0xC8);
        out.extend_from_slice(&(ext_payload.len() as u16).to_be_bytes());
    }
    out.push(99u8); // ExtType 99 (Lz4Block)
    out.extend_from_slice(&ext_payload);
    out
}

fn build_sample_holojong_rec() -> Vec<u8> {
    let mut buf = Vec::new();
    mp_array_hdr(&mut buf, 6);
    // [0] header/version
    mp_int(&mut buf, 1);
    // [1] room_info
    mp_array_hdr(&mut buf, 1);
    mp_str(&mut buf, "holo-room-001");
    // [2] player_info: 4 players
    mp_array_hdr(&mut buf, 4);
    for (seat, name) in ["Pekora", "Marine", "Fubuki", "Mio"].iter().enumerate() {
        mp_array_hdr(&mut buf, 2);
        mp_int(&mut buf, 0);
        mp_array_hdr(&mut buf, 3);
        mp_int(&mut buf, seat as i64);
        mp_int(&mut buf, 1000 + seat as i64);
        mp_array_hdr(&mut buf, 2);
        mp_int(&mut buf, 0);
        mp_str(&mut buf, name);
    }
    // [3] game_info
    mp_array_hdr(&mut buf, 2);
    mp_int(&mut buf, 0);
    mp_array_hdr(&mut buf, 3);
    mp_int(&mut buf, 0);
    mp_int(&mut buf, 4); // player_count
    mp_int(&mut buf, 25_000); // start score
    // [4] game_result_info
    mp_array_hdr(&mut buf, 1);
    mp_array_hdr(&mut buf, 4);
    for s in [26_000, 24_000, 25_000, 25_000] {
        mp_int(&mut buf, s);
    }
    // [5] message_logs
    mp_map_hdr(&mut buf, 1);
    mp_str(&mut buf, "messagelogs");
    mp_array_hdr(&mut buf, 5);

    // 1. Qipai (uid=2)
    mp_array_hdr(&mut buf, 2);
    mp_int(&mut buf, 2);
    mp_map_hdr(&mut buf, 7);
    mp_str(&mut buf, "zhuangfeng");
    mp_int(&mut buf, 0);
    mp_str(&mut buf, "jushu");
    mp_int(&mut buf, 0);
    mp_str(&mut buf, "changbang");
    mp_int(&mut buf, 0);
    mp_str(&mut buf, "lizhibang");
    mp_int(&mut buf, 0);
    mp_str(&mut buf, "defen");
    mp_array_hdr(&mut buf, 4);
    for _ in 0..4 {
        mp_int(&mut buf, 25_000);
    }
    mp_str(&mut buf, "baopai");
    mp_str(&mut buf, "m1");
    mp_str(&mut buf, "shoupai");
    mp_array_hdr(&mut buf, 4);
    mp_str(&mut buf, "m123p123s123z1122");
    mp_str(&mut buf, "m456p456s456z3344");
    mp_str(&mut buf, "m789p789s789z5566");
    mp_str(&mut buf, "m123p456s789z7712");

    // 2. Zimo (uid=3) seat 0 draws 3z
    mp_array_hdr(&mut buf, 2);
    mp_int(&mut buf, 3);
    mp_map_hdr(&mut buf, 2);
    mp_str(&mut buf, "l");
    mp_int(&mut buf, 0);
    mp_str(&mut buf, "p");
    mp_str(&mut buf, "z3");

    // 3. Dapai (uid=6) seat 0 discards 3z tsumogiri
    mp_array_hdr(&mut buf, 2);
    mp_int(&mut buf, 6);
    mp_map_hdr(&mut buf, 3);
    mp_str(&mut buf, "l");
    mp_int(&mut buf, 0);
    mp_str(&mut buf, "p");
    mp_str(&mut buf, "z3_");
    mp_str(&mut buf, "lizhiflag");
    mp_bool(&mut buf, false);

    // 4. Pingju (uid=17)
    mp_array_hdr(&mut buf, 2);
    mp_int(&mut buf, 17);
    mp_map_hdr(&mut buf, 1);
    mp_str(&mut buf, "fenpei");
    mp_array_hdr(&mut buf, 4);
    for d in [1_000, -1_000, 0, 0] {
        mp_int(&mut buf, d);
    }

    // 5. Jieju (uid=18)
    mp_array_hdr(&mut buf, 2);
    mp_int(&mut buf, 18);
    mp_map_hdr(&mut buf, 1);
    mp_str(&mut buf, "defen");
    mp_array_hdr(&mut buf, 4);
    for s in [26_000, 24_000, 25_000, 25_000] {
        mp_int(&mut buf, s);
    }

    let _ = mp_nil;
    wrap_lz4_ext99(&buf)
}

fn build_sample_riichicity_json() -> String {
    let mut pai_shan = vec![0x21; 136];
    // Set dora indicator at -5 to 0x21 (1m) and ura at -6 to 0x22 (2m)
    pai_shan[136 - 5] = 0x21;
    pai_shan[136 - 6] = 0x22;

    let deal_0 = json!({
        "hand_cards": [0x21, 0x22, 0x23, 0x01, 0x02, 0x03, 0x11, 0x12, 0x13, 0x31, 0x31, 0x41, 0x41, 0x51]
    })
    .to_string();
    let deal_1 = json!({
        "hand_cards": [0x24, 0x25, 0x26, 0x04, 0x05, 0x06, 0x14, 0x15, 0x16, 0x51, 0x51, 0x61, 0x61]
    })
    .to_string();
    let deal_2 = json!({
        "hand_cards": [0x27, 0x28, 0x29, 0x07, 0x08, 0x09, 0x17, 0x18, 0x19, 0x71, 0x71, 0x81, 0x81]
    })
    .to_string();
    let deal_3 = json!({
        "hand_cards": [0x21, 0x22, 0x23, 0x04, 0x05, 0x06, 0x17, 0x18, 0x19, 0x91, 0x91, 0x31, 0x41]
    })
    .to_string();
    let discard_0 = json!({
        "action": 11,
        "card": 0x51,
        "move_cards_pos": [14],
        "is_li_zhi": false
    })
    .to_string();
    let end_ev = json!({
        "end_type": 7,
        "user_profit": [
            {"user_id": 100, "point_profit": 1500},
            {"user_id": 101, "point_profit": -500},
            {"user_id": 102, "point_profit": -500},
            {"user_id": 103, "point_profit": -500}
        ]
    })
    .to_string();

    json!({
        "code": 0,
        "data": {
            "handRecord": [
                {
                    "quanFeng": 0x31,
                    "changCi": 1,
                    "benChangNum": 0,
                    "paiShan": pai_shan,
                    "players": [
                        {"userId": 100, "nickname": "Alice", "position": 0, "points": 25000},
                        {"userId": 101, "nickname": "Bob", "position": 1, "points": 25000},
                        {"userId": 102, "nickname": "Carol", "position": 2, "points": 25000},
                        {"userId": 103, "nickname": "Dave", "position": 3, "points": 25000}
                    ],
                    "handEventRecord": [
                        {"eventType": 1, "userId": 100, "data": deal_0},
                        {"eventType": 1, "userId": 101, "data": deal_1},
                        {"eventType": 1, "userId": 102, "data": deal_2},
                        {"eventType": 1, "userId": 103, "data": deal_3},
                        {"eventType": 4, "userId": 100, "data": discard_0},
                        {"eventType": 5, "userId": 0, "data": end_ev}
                    ]
                }
            ]
        }
    })
    .to_string()
}

#[test]
fn holojong_rec_detect_mjai_and_bkr_roundtrip() {
    let rec = build_sample_holojong_rec();
    assert!(is_holojong_rec(&rec));
    assert_eq!(detect_replay_format(&rec), Some(ReplayFormat::Holojong));

    let names = extract_holojong_players(&rec).unwrap();
    assert_eq!(names, vec!["Pekora", "Marine", "Fubuki", "Mio"]);

    let parsed = holojong_rec_to_mjai(&rec).unwrap();
    assert_eq!(parsed.room_id, "holo-room-001");
    assert_eq!(parsed.player_count, 4);
    assert_eq!(parsed.events.first().unwrap()["type"], "start_game");
    assert_eq!(parsed.events.last().unwrap()["type"], "end_game");

    let (fmt, bkr) =
        convert_replay_to_bkr(&rec, None, None, BkrRecorderConfig::compact_selfplay()).unwrap();
    assert_eq!(fmt, ReplayFormat::Holojong);
    assert_eq!(bkr.kyokus.len(), 1);

    let bkr_bytes = bkr.to_bytes().unwrap();
    assert_eq!(detect_replay_format(&bkr_bytes), Some(ReplayFormat::Bkr));
    let (fmt2, mjai_from_bkr) = convert_replay_to_mjai(&bkr_bytes, None).unwrap();
    assert_eq!(fmt2, ReplayFormat::Bkr);
    assert!(mjai_from_bkr.iter().any(|e| e["type"] == "dahai"));
}

#[test]
fn riichicity_json_detect_mjai_and_bkr_roundtrip() {
    assert_eq!(zxid_to_mjai(0x01).unwrap(), "1p");
    assert_eq!(zxid_to_mjai(0x19).unwrap(), "9s");
    assert_eq!(zxid_to_mjai(0x25).unwrap(), "5m");
    assert_eq!(zxid_to_mjai(0x31).unwrap(), "E");
    assert_eq!(zxid_to_mjai(0x91).unwrap(), "C");
    assert_eq!(zxid_to_mjai(0x105).unwrap(), "5pr");
    assert_eq!(zxid_to_mjai(0x115).unwrap(), "5sr");
    assert_eq!(zxid_to_mjai(0x125).unwrap(), "5mr");

    let raw_json = build_sample_riichicity_json();
    assert!(is_riichicity_json(&raw_json));
    assert_eq!(
        detect_replay_format(raw_json.as_bytes()),
        Some(ReplayFormat::RiichiCity)
    );

    let parsed = riichicity_json_to_mjai(&raw_json).unwrap();
    assert_eq!(parsed.names, vec!["Alice", "Bob", "Carol", "Dave"]);
    assert_eq!(parsed.player_count, 4);
    assert!(
        parsed
            .events
            .iter()
            .any(|e| e["type"] == "tsumo" && e["pai"] == "W")
    );
    assert!(
        parsed
            .events
            .iter()
            .any(|e| e["type"] == "dahai" && e["tsumogiri"] == true)
    );

    let (fmt, bkr) = convert_replay_to_bkr(
        raw_json.as_bytes(),
        None,
        None,
        BkrRecorderConfig::compact_selfplay(),
    )
    .unwrap();
    assert_eq!(fmt, ReplayFormat::RiichiCity);
    assert_eq!(bkr.kyokus.len(), 1);
}
