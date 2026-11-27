CREATE SCHEMA IF NOT EXISTS research;

CREATE TABLE IF NOT EXISTS research.pipe_insulation (
    source_id text PRIMARY KEY,
    title text NOT NULL,
    url text NOT NULL,
    notes text NOT NULL,
    sam3_phrases jsonb NOT NULL DEFAULT '[]' CHECK (jsonb_typeof(sam3_phrases) = 'array')
);

INSERT INTO research.pipe_insulation (source_id, title, url, notes, sam3_phrases)
VALUES
    ('jm-metal-jacketing', 'Johns Manville Metal Jacketing Installation Guide',
     'https://www.jm.com/content/dam/jm/global/en/insulation-systems/products/assets/installation-guide/jm-ind-metal-jacketing-install-guide.pdf',
     'Section 4.2 describes jacket joints and overlap. Use the guide to interpret visible pipe insulation and exposed substrate.',
     '["pipe insulation", "exposed copper pipe"]'),
    ('vip-paper', 'VIP pipe-insulation damage dataset paper',
     'https://zenodo.org/records/17097793',
     'Section 3.3.1 and Figure 5 define hole and open insulation for the metal-jacketed VIP examples. The pipe case uses these as reviewer classes.',
     '[]')
ON CONFLICT (source_id) DO NOTHING;
