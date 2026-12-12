# VL4 Dataset Storage

Raw and processed datasets are stored outside Git version control.

Expected POPE structure:

data/
    raw/
        POPE/
            images/
    processed/
        POPE/
            random.jsonl
            popular.jsonl
            adversarial.jsonl

Dataset versions, source information, and preprocessing details
must be documented in the experiment records.

Do not commit downloaded images or generated dataset files.
