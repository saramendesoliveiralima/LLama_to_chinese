CREATE TABLE levels (
    level_id INTEGER PRIMARY KEY,
    level_name TEXT UNIQUE NOT NULL
);
CREATE TABLE confidence (
    confidence_id INTEGER PRIMARY KEY,
    confidence_name TEXT UNIQUE NOT NULL
);
CREATE TABLE macro_structures (
    macro_structure_id INTEGER PRIMARY KEY,
    ms_name TEXT UNIQUE NOT NULL,
    pattern_raw TEXT,
    pattern_json TEXT
);
CREATE TABLE macro_units (
    macro_unit_id INTEGER PRIMARY KEY,
    mu_name TEXT UNIQUE NOT NULL,
    macro_structure_id INTEGER REFERENCES macro_structures(macro_structure_id) ON DELETE SET NULL,
    unit_json TEXT NOT NULL
);
CREATE TABLE swpc_code (
    code_id INTEGER PRIMARY KEY,
    code_unit TEXT UNIQUE NOT NULL,
    component_char TEXT NOT NULL,
    is_macro_unit INTEGER DEFAULT 0,
    macro_unit_id INTEGER REFERENCES macro_units(macro_unit_id) ON DELETE CASCADE
);
CREATE TABLE hanzi (
    hanzi_id INTEGER PRIMARY KEY,
    character_char TEXT NOT NULL,
    code_length INTEGER,
    num_units INTEGER,
    frequency REAL,
    category INTEGER,
    is_duplicated_char INTEGER,
    is_duplicated_code INTEGER,
    level_id INTEGER REFERENCES levels(level_id) ON DELETE SET NULL,
    confidence_id INTEGER REFERENCES confidence(confidence_id) ON DELETE SET NULL
);
CREATE INDEX idx_hanzi_char ON hanzi(character_char);
CREATE TABLE hanzi_swpc (
    hanzi_id INTEGER REFERENCES hanzi(hanzi_id) ON DELETE CASCADE,
    code_id INTEGER REFERENCES swpc_code(code_id) ON DELETE CASCADE,
    position INTEGER,
    PRIMARY KEY (hanzi_id, code_id, position)
);
CREATE TABLE bnf_structures (
    hanzi_id INTEGER PRIMARY KEY REFERENCES hanzi(hanzi_id) ON DELETE CASCADE,
    bnf_structure TEXT NOT NULL
);
CREATE TABLE swwc_words (
    word_id INTEGER PRIMARY KEY,
    word_text TEXT UNIQUE NOT NULL,
    freq REAL,
    swwc_expression TEXT NOT NULL
);
CREATE INDEX idx_swwc_word_text ON swwc_words(word_text);
CREATE TABLE swwc_word_components (
    word_id INTEGER REFERENCES swwc_words(word_id) ON DELETE CASCADE,
    position INTEGER NOT NULL,
    char_text TEXT NOT NULL,
    hanzi_id INTEGER REFERENCES hanzi(hanzi_id) ON DELETE SET NULL,
    role TEXT,
    PRIMARY KEY (word_id, position)
);
