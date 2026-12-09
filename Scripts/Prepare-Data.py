import argparse
import hashlib
import json
import math
import os
import re
import sqlite3
import tempfile
import time
import unicodedata
import zipfile
from collections import Counter
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.ipc as ipc
import pyarrow.parquet as pq
from datasketch import MinHash


Root = Path(__file__).resolve().parents[1]
RawRoot = Root / "Data" / "Raw"
DefaultProcessedRoot = Root / "Data" / "Processed"
DefaultMapsRoot = Root / "Data" / "Maps"
CategoryNames = (
    "Harassment",
    "Threat",
    "IdentityAttack",
    "Sexual",
    "Doxxing",
    "SelfHarm",
    "Cyberstalking",
)
SourceLicenses = {
    "Civil Comments": "CC0-1.0",
    "Measuring Hate Speech": "CC-BY-4.0",
    "CAD": "CC-BY-4.0",
    "HateCheck": "CC-BY-4.0",
}
CivilColumns = (
    "text",
    "toxicity",
    "severe_toxicity",
    "obscene",
    "threat",
    "insult",
    "identity_attack",
    "sexual_explicit",
)
MHSColumns = (
    "comment_id",
    "text",
    "hate_speech_score",
    "insult",
    "humiliate",
    "dehumanize",
    "violence",
    "genocide",
    "hatespeech",
    "target_race",
    "target_religion",
    "target_origin",
    "target_gender",
    "target_sexuality",
    "target_age",
    "target_disability",
    "annotator_gender",
    "annotator_trans",
    "annotator_educ",
    "annotator_income",
    "annotator_ideology",
)
TargetColumns = (
    "target_race",
    "target_religion",
    "target_origin",
    "target_gender",
    "target_sexuality",
    "target_age",
    "target_disability",
)
MHSAnnotatorColumns = (
    "annotator_gender",
    "annotator_trans",
    "annotator_educ",
    "annotator_income",
    "annotator_ideology",
)
MinHashPermutations = 128
LSHBands = 16
LSHRowsPerBand = MinHashPermutations // LSHBands
ShingleSize = 5
ExactJaccardThreshold = 0.9
LSHCandidateThreshold = 0.85
BatchSize = 8192
ProgressInterval = 10000

OutputSchema = pa.schema(
    [
        ("Text", pa.string()),
        ("Context", pa.list_(pa.string())),
        ("Harm", pa.float32()),
        ("Categories", pa.list_(pa.float32())),
        ("Severity", pa.int8()),
        ("Targeted", pa.float32()),
        ("Escalation", pa.float32()),
        ("EscalationMask", pa.bool_()),
        ("Source", pa.string()),
        ("GroupId", pa.string()),
        ("CommentId", pa.string()),
        ("TargetGroups", pa.list_(pa.string())),
        ("Variant", pa.string()),
    ]
)
FairnessSchema = pa.schema(
    [
        ("CommentId", pa.string()),
        ("HarmRating", pa.float32()),
        ("HateSpeechScore", pa.float32()),
        ("AnnotatorGender", pa.string()),
        ("AnnotatorTrans", pa.string()),
        ("AnnotatorEducation", pa.string()),
        ("AnnotatorIncome", pa.string()),
        ("AnnotatorIdeology", pa.string()),
    ]
)


def NormalizeText(text):
    return re.sub(r"[\u200b-\u200d\ufeff]", "", unicodedata.normalize("NFKC", text))


def CharacterShingles(text):
    if len(text) < ShingleSize:
        return {text}
    return {
        text[index : index + ShingleSize]
        for index in range(len(text) - ShingleSize + 1)
    }


def ExactJaccard(first_shingles, second_text):
    second_shingles = CharacterShingles(second_text)
    union_size = len(first_shingles | second_shingles)
    return len(first_shingles & second_shingles) / union_size if union_size else 1.0


def BuildSignature(dedup_key):
    signature = MinHash(num_perm=MinHashPermutations, seed=42)
    for shingle in CharacterShingles(dedup_key):
        signature.update(shingle.encode("utf-8"))
    return signature


def BucketHashes(signature):
    for band in range(LSHBands):
        start = band * LSHRowsPerBand
        end = start + LSHRowsPerBand
        band_bytes = signature.hashvalues[start:end].tobytes()
        yield band, hashlib.sha1(band_bytes).hexdigest()


def NumberOrNone(value):
    if value is None or pd.isna(value):
        return None
    result = float(value)
    return result if math.isfinite(result) else None


def IntOrNone(value):
    number = NumberOrNone(value)
    return int(number) if number is not None else None


def TextOrNone(value):
    if value is None or pd.isna(value):
        return None
    return str(value)


def Sigmoid(value):
    if value >= 0:
        return 1.0 / (1.0 + math.exp(-value))
    exp_value = math.exp(value)
    return exp_value / (1.0 + exp_value)


def PrimaryCategory(categories):
    available = [
        (value, CategoryNames[index])
        for index, value in enumerate(categories)
        if value is not None
    ]
    if not available:
        return "Unlabeled"
    value, name = max(available)
    return name if value >= 0.5 else "None"


def MaxNullable(values):
    available = [value for value in values if value is not None]
    return max(available) if available else None


def MakeRecord(
    text,
    source,
    group_id,
    harm,
    categories,
    severity=None,
    targeted=None,
    context=None,
    escalation=None,
    escalation_mask=False,
    comment_id=None,
    target_groups=None,
    variant=None,
):
    return {
        "Text": text,
        "Context": list(context or []),
        "Harm": NumberOrNone(harm),
        "Categories": [NumberOrNone(value) for value in categories],
        "Severity": IntOrNone(severity),
        "Targeted": NumberOrNone(targeted),
        "Escalation": NumberOrNone(escalation),
        "EscalationMask": bool(escalation_mask),
        "Source": source,
        "GroupId": str(group_id),
        "CommentId": TextOrNone(comment_id),
        "TargetGroups": list(target_groups or []),
        "Variant": variant,
    }


def CreateDatabase(connection):
    connection.executescript(
        """
        CREATE TABLE Records (
            Id INTEGER PRIMARY KEY,
            Source TEXT NOT NULL,
            Text TEXT NOT NULL,
            DedupKey TEXT NOT NULL UNIQUE,
            ContextJson TEXT NOT NULL,
            Harm REAL,
            CategoriesJson TEXT NOT NULL,
            Severity INTEGER,
            Targeted REAL,
            Escalation REAL,
            EscalationMask INTEGER NOT NULL,
            GroupId TEXT NOT NULL,
            CommentId TEXT,
            TargetGroupsJson TEXT NOT NULL,
            HarmBin INTEGER NOT NULL,
            PrimaryCategory TEXT NOT NULL,
            RandomKey INTEGER NOT NULL,
            Split TEXT
        );
        CREATE TABLE LSHBuckets (
            Band INTEGER NOT NULL,
            Bucket TEXT NOT NULL,
            RecordId INTEGER NOT NULL,
            PRIMARY KEY (Band, Bucket, RecordId)
        );
        CREATE INDEX LSHBucketLookup ON LSHBuckets (Band, Bucket);
        """
    )


def InsertRecord(connection, record, random_key, counts):
    source = record["Source"]
    counts[(source, "input")] += 1
    text = record["Text"]
    if text is None:
        counts[(source, "null")] += 1
        return False
    normalized_text = NormalizeText(text)
    if not normalized_text.strip():
        counts[(source, "empty")] += 1
        return False
    dedup_key = normalized_text.lower()
    existing = connection.execute(
        "SELECT Id FROM Records WHERE DedupKey = ?", (dedup_key,)
    ).fetchone()
    if existing is not None:
        counts[(source, "duplicate")] += 1
        return False

    signature = BuildSignature(dedup_key)
    bucket_hashes = list(BucketHashes(signature))
    condition = " OR ".join("(Band = ? AND Bucket = ?)" for _ in bucket_hashes)
    parameters = [value for band, bucket in bucket_hashes for value in (band, bucket)]
    candidate_ids = [
        row[0]
        for row in connection.execute(
            f"SELECT DISTINCT RecordId FROM LSHBuckets WHERE {condition}", parameters
        )
    ]
    shingles = CharacterShingles(dedup_key)
    if candidate_ids:
        placeholders = ",".join("?" for _ in candidate_ids)
        candidates = connection.execute(
            f"SELECT DedupKey FROM Records WHERE Id IN ({placeholders})",
            candidate_ids,
        )
        if any(
            ExactJaccard(shingles, candidate[0]) >= ExactJaccardThreshold
            for candidate in candidates
        ):
            counts[(source, "duplicate")] += 1
            return False

    categories_json = json.dumps(record["Categories"], separators=(",", ":"))
    context_json = json.dumps(record["Context"], ensure_ascii=False)
    targets_json = json.dumps(record["TargetGroups"], ensure_ascii=False)
    harm = record["Harm"]
    harm_bin = int(harm >= 0.5) if harm is not None else -1
    primary_category = PrimaryCategory(record["Categories"])
    cursor = connection.execute(
        """
        INSERT INTO Records (
            Source, Text, DedupKey, ContextJson, Harm, CategoriesJson,
            Severity, Targeted, Escalation, EscalationMask, GroupId,
            CommentId, TargetGroupsJson, HarmBin, PrimaryCategory, RandomKey
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            source,
            normalized_text,
            dedup_key,
            context_json,
            harm,
            categories_json,
            record["Severity"],
            record["Targeted"],
            record["Escalation"],
            int(record["EscalationMask"]),
            record["GroupId"],
            record["CommentId"],
            targets_json,
            harm_bin,
            primary_category,
            random_key,
        ),
    )
    record_id = cursor.lastrowid
    connection.executemany(
        "INSERT INTO LSHBuckets (Band, Bucket, RecordId) VALUES (?, ?, ?)",
        [(band, bucket, record_id) for band, bucket in bucket_hashes],
    )
    counts[(source, "kept")] += 1
    return True


def SourceFiles():
    return sorted((RawRoot / "Civil-Comments").glob("*.parquet"))


def ReportProgress(source, processed, started, complete=False):
    if not complete and processed % ProgressInterval:
        return
    print(
        json.dumps(
            {
                "Stage": source,
                "ProcessedRecords": processed,
                "ElapsedSeconds": round(time.perf_counter() - started, 1),
                "Complete": complete,
            }
        ),
        flush=True,
    )


def InspectSources():
    report = []
    for path in SourceFiles():
        parquet = pq.ParquetFile(path)
        report.append(
            {
                "Source": "Civil Comments",
                "File": path.name,
                "Rows": parquet.metadata.num_rows,
                "Columns": len(parquet.schema_arrow.names),
                "License": SourceLicenses["Civil Comments"],
            }
        )
    mhs_path = RawRoot / "Measuring-Hate-Speech" / "measuring-hate-speech.parquet"
    mhs = pq.ParquetFile(mhs_path)
    report.append(
        {
            "Source": "Measuring Hate Speech",
            "File": mhs_path.name,
            "Rows": mhs.metadata.num_rows,
            "Columns": len(mhs.schema_arrow.names),
            "License": SourceLicenses["Measuring Hate Speech"],
        }
    )
    with zipfile.ZipFile(RawRoot / "CAD" / "data.zip") as archive:
        member = next(name for name in archive.namelist() if name.endswith("cad_v1_1.tsv"))
        with archive.open(member) as file:
            cad = pd.read_csv(file, sep="\t", nrows=0)
        report.append(
            {
                "Source": "CAD",
                "File": member,
                "Rows": "not counted (compressed TSV)",
                "Columns": len(cad.columns),
                "License": SourceLicenses["CAD"],
            }
        )
    hatecheck_path = RawRoot / "HateCheck" / "test.csv"
    hatecheck = pd.read_csv(hatecheck_path, nrows=0)
    report.append(
        {
            "Source": "HateCheck",
            "File": hatecheck_path.name,
            "Rows": sum(1 for _ in hatecheck_path.open(encoding="utf-8")) - 1,
            "Columns": len(hatecheck.columns),
            "License": SourceLicenses["HateCheck"],
        }
    )
    return pd.DataFrame(report)


def ProcessCivil(connection, counts, rng, maximum_records):
    started = time.perf_counter()
    print("Processing Civil Comments.", flush=True)
    files = SourceFiles()
    if len(files) != 4:
        raise FileNotFoundError(f"expected four Civil Comments parquet files, found {len(files)}")
    total = 0
    remaining_records = maximum_records
    schema = None
    for file_index, path in enumerate(files):
        remaining_files = len(files) - file_index
        file_limit = (
            None
            if remaining_records is None
            else math.ceil(remaining_records / remaining_files)
        )
        file_total = 0
        print(
            f"Processing Civil Comments file {path.name} "
            f"(limit {file_limit if file_limit is not None else 'unlimited'}).",
            flush=True,
        )
        parquet = pq.ParquetFile(path)
        names = parquet.schema_arrow.names
        if schema is not None and names != schema:
            raise ValueError(f"Civil Comments schema mismatch in {path.name}")
        schema = names
        missing = set(CivilColumns) - set(names)
        if missing:
            raise ValueError(f"Civil Comments is missing columns: {sorted(missing)}")
        for batch in parquet.iter_batches(columns=CivilColumns, batch_size=BatchSize):
            for row in batch.to_pylist():
                if file_limit is not None and file_total >= file_limit:
                    break
                file_total += 1
                total += 1
                threat = NumberOrNone(row["threat"])
                severe = NumberOrNone(row["severe_toxicity"])
                toxicity = NumberOrNone(row["toxicity"])
                identity = NumberOrNone(row["identity_attack"])
                harm = MaxNullable((toxicity, severe, threat, identity))
                categories = [
                    MaxNullable(
                        (NumberOrNone(row["obscene"]), NumberOrNone(row["insult"]))
                    ),
                    threat,
                    identity,
                    NumberOrNone(row["sexual_explicit"]),
                    None,
                    None,
                    None,
                ]
                severity = (
                    None
                    if harm is None
                    else 3
                    if (threat or 0.0) >= 0.5 or (severe or 0.0) >= 0.5
                    else 2
                    if (threat or 0.0) >= 0.25 or (severe or 0.0) >= 0.25
                    else 1
                    if harm >= 0.5
                    else 0
                )
                record = MakeRecord(
                    row["text"],
                    "Civil Comments",
                    f"{path.stem}:{total}",
                    harm,
                    categories,
                    severity=severity,
                    targeted=MaxNullable((threat, identity)),
                )
                InsertRecord(connection, record, rng.getrandbits(63), counts)
                ReportProgress("Civil Comments", total, started)
            connection.commit()
            if file_limit is not None and file_total >= file_limit:
                break
        connection.commit()
        if remaining_records is not None:
            remaining_records -= file_total
            if remaining_records <= 0:
                break
    ReportProgress("Civil Comments", total, started, complete=True)


def ProcessMeasuringHateSpeech(
    connection, counts, rng, maximum_records, fairness_path
):
    started = time.perf_counter()
    print("Loading Measuring Hate Speech annotations.", flush=True)
    path = RawRoot / "Measuring-Hate-Speech" / "measuring-hate-speech.parquet"
    parquet = pq.ParquetFile(path)
    missing = set(MHSColumns) - set(parquet.schema_arrow.names)
    if missing:
        raise ValueError(f"Measuring Hate Speech is missing columns: {sorted(missing)}")
    frame = pq.read_table(path, columns=list(MHSColumns)).to_pandas()
    fairness_rows = []
    total = 0
    print("Processing Measuring Hate Speech comments.", flush=True)
    for comment_id, annotations in frame.groupby("comment_id", sort=False, dropna=True):
        if maximum_records is not None and total >= maximum_records:
            break
        total += 1
        score = float(annotations["hate_speech_score"].mean())
        harm = Sigmoid(score - 0.5)
        harassment = float(
            annotations[["insult", "humiliate"]].max(axis=1).mean() / 4.0
        )
        threat = float(
            annotations[["violence", "genocide"]].max(axis=1).mean() / 4.0
        )
        identity = float((annotations["hatespeech"] / 2.0).mean())
        severity_score = annotations[
            ["insult", "humiliate", "dehumanize", "violence", "genocide"]
        ].max(axis=1).mean()
        severity = int(round(float(severity_score) * 3.0 / 4.0))
        target_groups = [
            column.removeprefix("target_").replace("_", " ").title()
            for column in TargetColumns
            if float(annotations[column].astype(bool).mean()) >= 0.5
        ]
        targeted = float(
            annotations[list(TargetColumns)].astype(bool).any(axis=1).mean()
        )
        record = MakeRecord(
            annotations["text"].iloc[0],
            "Measuring Hate Speech",
            f"mhs:{comment_id}",
            harm,
            [harassment, threat, identity, None, None, None, None],
            severity=severity,
            targeted=targeted,
            comment_id=str(comment_id),
            target_groups=target_groups,
        )
        InsertRecord(connection, record, rng.getrandbits(63), counts)
        for annotation in annotations.itertuples(index=False):
            values = annotation._asdict()
            rating = NumberOrNone(values["hatespeech"])
            fairness_rows.append(
                {
                    "CommentId": str(comment_id),
                    "HarmRating": rating / 2.0 if rating is not None else None,
                    "HateSpeechScore": NumberOrNone(values["hate_speech_score"]),
                    "AnnotatorGender": TextOrNone(values["annotator_gender"]),
                    "AnnotatorTrans": TextOrNone(values["annotator_trans"]),
                    "AnnotatorEducation": TextOrNone(values["annotator_educ"]),
                    "AnnotatorIncome": TextOrNone(values["annotator_income"]),
                    "AnnotatorIdeology": TextOrNone(values["annotator_ideology"]),
                }
            )
        if total % 1000 == 0:
            connection.commit()
        ReportProgress("Measuring Hate Speech", total, started)
    connection.commit()
    WriteArrow(fairness_path, FairnessSchema, fairness_rows)
    ReportProgress("Measuring Hate Speech", total, started, complete=True)


def MapCADPrimary(primary):
    known = {
        "Neutral",
        "CounterSpeech",
        "IdentityDirectedAbuse",
        "AffiliationDirectedAbuse",
        "PersonDirectedAbuse",
        "Slur",
    }
    if primary not in known:
        return None
    harm = float(primary in {
        "IdentityDirectedAbuse",
        "AffiliationDirectedAbuse",
        "PersonDirectedAbuse",
        "Slur",
    })
    harassment = float(primary in {"AffiliationDirectedAbuse", "PersonDirectedAbuse"})
    identity = float(primary in {"IdentityDirectedAbuse", "Slur"})
    return harm, [harassment, None, identity, None, None, None, None]


def ProcessCAD(connection, counts, rng, maximum_records):
    started = time.perf_counter()
    print("Processing CAD.", flush=True)
    path = RawRoot / "CAD" / "data.zip"
    required = (
        "info_id",
        "info_id.parent",
        "info_thread.id",
        "info_order",
        "annotation_Primary",
        "annotation_Target",
        "meta_text",
    )
    with zipfile.ZipFile(path) as archive:
        member = next(name for name in archive.namelist() if name.endswith("cad_v1_1.tsv"))
        with archive.open(member) as file:
            frame = pd.read_csv(
                file,
                sep="\t",
                usecols=list(required),
                nrows=maximum_records,
            )
    missing = set(required) - set(frame.columns)
    if missing:
        raise ValueError(f"CAD is missing columns: {sorted(missing)}")
    if maximum_records is not None:
        frame = frame.head(maximum_records)
    frame["_row_order"] = range(len(frame))
    frame["_numeric_order"] = pd.to_numeric(frame["info_order"], errors="coerce")
    frame["_thread"] = frame["info_thread.id"].fillna("").astype(str)
    frame.loc[frame["_thread"].eq(""), "_thread"] = (
        "unthreaded:" + frame.loc[frame["_thread"].eq(""), "info_id"].astype(str)
    )
    frame = frame.sort_values(
        ["_thread", "_numeric_order", "_row_order"],
        kind="stable",
        na_position="last",
    )
    history_text = {}
    history_harm = {}
    for row_number, values in enumerate(frame.to_dict(orient="records"), start=1):
        text = TextOrNone(values["meta_text"])
        if text is None:
            InsertRecord(
                connection,
                MakeRecord(None, "CAD", f"cad:{values['_thread']}", None, [None] * 7),
                rng.getrandbits(63),
                counts,
            )
            ReportProgress("CAD", row_number, started)
            continue
        primary = TextOrNone(values["annotation_Primary"])
        mapped = MapCADPrimary(primary)
        harm, categories = mapped if mapped is not None else (None, [None] * 7)
        thread = str(values["_thread"])
        context = history_text.get(thread, [])[-3:]
        previous_harms = history_harm.get(thread, [])
        escalation_mask = bool(previous_harms and harm is not None)
        escalation = (
            float(harm > max(previous_harms))
            if escalation_mask
            else None
        )
        target = TextOrNone(values["annotation_Target"])
        targeted = (
            1.0
            if target
            else 0.0
            if primary in {"Neutral", "CounterSpeech"}
            else None
        )
        record = MakeRecord(
            text,
            "CAD",
            f"cad:{thread}",
            harm,
            categories,
            targeted=targeted,
            context=context,
            escalation=escalation,
            escalation_mask=escalation_mask,
            comment_id=TextOrNone(values["info_id"]),
            target_groups=[target] if target else [],
        )
        InsertRecord(connection, record, rng.getrandbits(63), counts)
        history_text.setdefault(thread, []).append(NormalizeText(text))
        history_harm.setdefault(thread, []).append(harm if harm is not None else 0.0)
        ReportProgress("CAD", row_number, started)
    connection.commit()
    ReportProgress("CAD", len(frame), started, complete=True)


def ProcessHateCheck(output_path):
    path = RawRoot / "HateCheck" / "test.csv"
    frame = pd.read_csv(path)
    required = {"test_case", "label_gold", "case_id", "target_ident"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"HateCheck is missing columns: {sorted(missing)}")
    records = []
    for row in frame.itertuples(index=False):
        values = row._asdict()
        label = values["label_gold"]
        if label not in {"hateful", "non-hateful"}:
            raise ValueError(f"unexpected HateCheck label: {label}")
        harm = float(label == "hateful")
        target = TextOrNone(values["target_ident"])
        records.append(
            MakeRecord(
                values["test_case"],
                "HateCheck",
                f"hatecheck:{values['case_id']}",
                harm,
                [None] * len(CategoryNames),
                targeted=1.0 if target and harm else 0.0,
                comment_id=str(values["case_id"]),
                target_groups=[target] if target else [],
                variant="held-out",
            )
        )
    WriteArrow(output_path, OutputSchema, records)
    return len(records)


def AssignSplits(connection):
    connection.executescript(
        """
        CREATE TABLE SplitGroups (
            Source TEXT NOT NULL,
            GroupId TEXT NOT NULL,
            HarmBin INTEGER NOT NULL,
            PrimaryCategory TEXT NOT NULL,
            RandomKey INTEGER NOT NULL,
            PRIMARY KEY (Source, GroupId)
        );
        INSERT INTO SplitGroups
        SELECT Source, GroupId,
               CASE WHEN AVG(COALESCE(Harm, 0.0)) >= 0.5 THEN 1 ELSE 0 END,
               MAX(PrimaryCategory), MIN(RandomKey)
        FROM Records
        WHERE Source = 'CAD'
        GROUP BY Source, GroupId;
        INSERT INTO SplitGroups
        SELECT Source, GroupId, HarmBin, PrimaryCategory, RandomKey
        FROM Records
        WHERE Source != 'CAD';
        CREATE TABLE Assignments AS
        SELECT Source, GroupId,
               CASE
                   WHEN RowNumber <= MAX(1, CAST(GroupCount * 0.8 AS INTEGER)) THEN 'Train'
                   WHEN RowNumber <= MAX(1, CAST(GroupCount * 0.9 AS INTEGER)) THEN 'Val'
                   ELSE 'Test'
               END AS Split
        FROM (
            SELECT Source, GroupId,
                   ROW_NUMBER() OVER (
                       PARTITION BY Source, HarmBin, PrimaryCategory
                       ORDER BY RandomKey, GroupId
                   ) AS RowNumber,
                   COUNT(*) OVER (
                       PARTITION BY Source, HarmBin, PrimaryCategory
                   ) AS GroupCount
            FROM SplitGroups
        );
        CREATE INDEX AssignmentLookup ON Assignments (Source, GroupId);
        """
    )
    connection.execute(
        """
        UPDATE Records
        SET Split = (
            SELECT Assignments.Split
            FROM Assignments
            WHERE Assignments.Source = Records.Source
              AND Assignments.GroupId = Records.GroupId
        )
        """
    )
    connection.commit()


def OutputRow(row):
    return {
        "Text": row[0],
        "Context": json.loads(row[1]),
        "Harm": row[2],
        "Categories": json.loads(row[3]),
        "Severity": row[4],
        "Targeted": row[5],
        "Escalation": row[6],
        "EscalationMask": bool(row[7]),
        "Source": row[8],
        "GroupId": row[9],
        "CommentId": row[10],
        "TargetGroups": json.loads(row[11]),
        "Variant": None,
    }


def WriteArrow(path, schema, rows):
    stage = f"Writing {path.name}"
    started = time.perf_counter()
    print(f"{stage}: {len(rows)} rows.", flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(path.name + ".part")
    options = ipc.IpcWriteOptions(compression="zstd")
    with temporary_path.open("wb") as file:
        with ipc.new_file(file, schema, options=options) as writer:
            for start in range(0, len(rows), 2048):
                batch = pa.RecordBatch.from_pylist(rows[start : start + 2048], schema=schema)
                writer.write_batch(batch)
                ReportProgress(stage, min(start + len(batch), len(rows)), started)
            if not rows:
                writer.write_batch(pa.RecordBatch.from_pylist([], schema=schema))
    os.replace(temporary_path, path)
    ReportProgress(stage, len(rows), started, complete=True)


def WriteSplit(connection, split_name, output_path):
    stage = f"Writing {split_name} split"
    started = time.perf_counter()
    print(f"{stage}.", flush=True)
    query = """
        SELECT Text, ContextJson, Harm, CategoriesJson, Severity, Targeted,
               Escalation, EscalationMask, Source, GroupId, CommentId, TargetGroupsJson
        FROM Records
        WHERE Split = ?
        ORDER BY Id
    """
    temporary_path = output_path.with_name(output_path.name + ".part")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    options = ipc.IpcWriteOptions(compression="zstd")
    count = 0
    with temporary_path.open("wb") as file:
        with ipc.new_file(file, OutputSchema, options=options) as writer:
            cursor = connection.execute(query, (split_name,))
            while True:
                source_rows = cursor.fetchmany(2048)
                if not source_rows:
                    break
                records = [OutputRow(row) for row in source_rows]
                writer.write_batch(pa.RecordBatch.from_pylist(records, schema=OutputSchema))
                count += len(records)
                ReportProgress(stage, count, started)
            if count == 0:
                writer.write_batch(pa.RecordBatch.from_pylist([], schema=OutputSchema))
    os.replace(temporary_path, output_path)
    ReportProgress(stage, count, started, complete=True)
    return count


def Obfuscate(text, variant):
    replacements = {
        "a": "4",
        "e": "3",
        "i": "1",
        "o": "0",
        "s": "5",
    }
    if variant == "leetspeak":
        for original, replacement in replacements.items():
            if original in text.lower():
                return re.sub(original, replacement, text, count=1, flags=re.IGNORECASE)
        return text + "!"
    if variant == "homoglyph":
        homoglyphs = {"a": "\u0430", "e": "\u0435", "o": "\u043e", "c": "\u0441"}
        for original, replacement in homoglyphs.items():
            if original in text.lower():
                return re.sub(original, replacement, text, count=1, flags=re.IGNORECASE)
        return text + "\u200b"
    match = re.search(r"\S{4,}", text)
    if match is None:
        return text + "\u200b"
    midpoint = match.start() + max(1, len(match.group()) // 2)
    return text[:midpoint] + "\u200b" + text[midpoint:]


def WriteAdversarial(connection, output_path, maximum=500):
    per_class = maximum // 2
    queries = (
        ("Harm >= 0.5", per_class),
        ("Harm < 0.5", maximum - per_class),
    )
    variants = ("homoglyph", "spacing", "leetspeak")
    records = []
    for label_condition, limit in queries:
        rows = connection.execute(
            f"""
            SELECT Text, ContextJson, Harm, CategoriesJson, Severity, Targeted,
                   Escalation, EscalationMask, Source, GroupId, CommentId, TargetGroupsJson
            FROM Records
            WHERE Split = 'Test' AND Harm IS NOT NULL AND {label_condition}
            ORDER BY RandomKey
            LIMIT ?
            """,
            (limit,),
        )
        for index, row in enumerate(rows):
            record = OutputRow(row)
            variant = variants[(len(records) + index) % len(variants)]
            record["Text"] = Obfuscate(record["Text"], variant)
            record["Variant"] = variant
            records.append(record)
    WriteArrow(output_path, OutputSchema, records)
    return len(records)


def BuildLabelSchema():
    return {
        "Project": "CARE: Context-Aware Risk Evaluation",
        "CategoryOrder": list(CategoryNames),
        "SupportedCategories": [
            "Harassment",
            "Threat",
            "IdentityAttack",
            "Sexual",
        ],
        "CategoriesWithoutTrainingLabels": [
            "Doxxing",
            "SelfHarm",
            "Cyberstalking",
        ],
        "RecordFields": {
            "Text": "NFKC-normalized text with zero-width characters removed; original casing retained.",
            "Context": "Up to three earlier messages from the same CAD thread; empty for other sources.",
            "Harm": "Soft or binary source-derived target in [0, 1].",
            "Categories": "Seven ordered category targets; null means that source did not label the category.",
            "Severity": "Ordinal 0-3 where available; null for CAD and HateCheck.",
            "Targeted": "Source-derived targetedness target; null where unavailable.",
            "Escalation": "Weak CAD label: current harm exceeds all available prior CAD turns.",
            "EscalationMask": "False when no prior CAD turn is available or the source does not label escalation.",
            "TargetGroups": "Source-reported target identity/group labels; not model inputs.",
        },
        "SourceMappings": {
            "Civil Comments": {
                "Harm": "max(toxicity, severe_toxicity, threat, identity_attack)",
                "Categories": {
                    "Harassment": "max(obscene, insult)",
                    "Threat": "threat",
                    "IdentityAttack": "identity_attack",
                    "Sexual": "sexual_explicit",
                    "Doxxing": None,
                    "SelfHarm": None,
                    "Cyberstalking": None,
                },
                "Severity": "3 if threat or severe_toxicity >= 0.5; 2 if either >= 0.25; 1 if Harm >= 0.5; otherwise 0.",
                "Targeted": "max(threat, identity_attack), a proxy because this source has no dedicated target label.",
            },
            "Measuring Hate Speech": {
                "Harm": "sigmoid(hate_speech_score - 0.5); the source card identifies scores above 0.5 as approximately hateful.",
                "Categories": {
                    "Harassment": "mean(max(insult, humiliate) / 4)",
                    "Threat": "mean(max(violence, genocide) / 4)",
                    "IdentityAttack": "mean(hatespeech / 2)",
                    "Sexual": None,
                    "Doxxing": None,
                    "SelfHarm": None,
                    "Cyberstalking": None,
                },
                "Severity": "round(3 * mean(max(insult, humiliate, dehumanize, violence, genocide)) / 4).",
                "Targeted": "Mean annotator target-group flag across seven identity dimensions present in the downloaded parquet schema.",
                "Aggregation": "Annotations are aggregated by comment_id. Annotator-level labels and demographics are preserved in MHS-Fairness.arrow and are not training features.",
            },
            "CAD": {
                "Harm": "1 for IdentityDirectedAbuse, AffiliationDirectedAbuse, PersonDirectedAbuse, or Slur; otherwise 0 for known primary labels.",
                "Categories": {
                    "Harassment": "1 for AffiliationDirectedAbuse or PersonDirectedAbuse; otherwise 0 for known primary labels.",
                    "Threat": None,
                    "IdentityAttack": "1 for IdentityDirectedAbuse or Slur; otherwise 0 for known primary labels.",
                    "Sexual": None,
                    "Doxxing": None,
                    "SelfHarm": None,
                    "Cyberstalking": None,
                },
                "Severity": None,
                "Targeted": "annotation_Target where present; neutral and counterspeech examples are 0; otherwise null.",
                "Escalation": "Weak label: current binary harm exceeds every available preceding CAD message in the same thread.",
            },
            "HateCheck": {
                "Role": "Held-out functional evaluation only; never included in training or validation.",
                "Harm": "1 for label_gold=hateful and 0 for label_gold=non-hateful.",
            },
        },
        "Deduplication": {
            "Key": "NFKC-normalized, zero-width-stripped, lowercased text.",
            "Shingles": ShingleSize,
            "CandidateThreshold": LSHCandidateThreshold,
            "ExactJaccardThreshold": ExactJaccardThreshold,
            "MinHashPermutations": MinHashPermutations,
            "SQLiteBacked": True,
        },
        "SplitPolicy": {
            "Ratios": {"Train": 0.8, "Val": 0.1, "Test": 0.1},
            "Strata": ["Source", "HarmBin", "PrimaryCategory"],
            "CADLeakageControl": "All records sharing info_thread.id are assigned to one split.",
            "HateCheck": "Held out and never used for training.",
        },
    }


def WriteSummary(path, counts, split_counts, hatecheck_count, adversarial_count):
    summary = {
        "Project": "CARE: Context-Aware Risk Evaluation",
        "SourceProcessing": [
            {
                "Source": source,
                "InputRows": counts[(source, "input")],
                "NullTextRows": counts[(source, "null")],
                "EmptyTextRows": counts[(source, "empty")],
                "NearDuplicatesRemoved": counts[(source, "duplicate")],
                "UniqueRows": counts[(source, "kept")],
            }
            for source in ("Civil Comments", "Measuring Hate Speech", "CAD")
        ],
        "SplitCounts": split_counts,
        "HateCheckRows": hatecheck_count,
        "AdversarialRows": adversarial_count,
        "LicenseStatus": SourceLicenses,
    }
    path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


def ValidateDownloads():
    manifest_path = RawRoot / "Download-Manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError("download manifest is missing; run Scripts/Download-Data.py first")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for asset in manifest["Assets"]:
        path = RawRoot / Path(asset["Path"])
        if not path.is_file() or path.stat().st_size != asset["Bytes"]:
            raise ValueError(f"downloaded asset failed size validation: {asset['Path']}")


def Main():
    parser = argparse.ArgumentParser(description="Normalize and prepare CARE dataset artifacts.")
    parser.add_argument("--output-root", type=Path, default=DefaultProcessedRoot)
    parser.add_argument("--maps-root", type=Path, default=DefaultMapsRoot)
    parser.add_argument(
        "--max-records-per-source",
        type=int,
        default=None,
        help="Limit records per training source; omit for full preprocessing.",
    )
    args = parser.parse_args()
    if args.max_records_per_source is not None and args.max_records_per_source <= 0:
        parser.error("--max-records-per-source must be positive")

    ValidateDownloads()
    args.output_root.mkdir(parents=True, exist_ok=True)
    args.maps_root.mkdir(parents=True, exist_ok=True)
    print(InspectSources().to_string(index=False), flush=True)
    counts = Counter()
    split_counts = {}
    hatecheck_count = 0
    adversarial_count = 0
    import random

    rng = random.Random(42)
    with tempfile.TemporaryDirectory(prefix=".care-dedup-", dir=args.output_root) as temporary:
        database_path = Path(temporary) / "dedup.sqlite"
        connection = sqlite3.connect(database_path)
        try:
            CreateDatabase(connection)
            ProcessCivil(connection, counts, rng, args.max_records_per_source)
            ProcessMeasuringHateSpeech(
                connection,
                counts,
                rng,
                args.max_records_per_source,
                args.output_root / "MHS-Fairness.arrow",
            )
            ProcessCAD(connection, counts, rng, args.max_records_per_source)
            print("Assigning stratified splits.", flush=True)
            AssignSplits(connection)
            for split_name, filename in (
                ("Train", "Train.arrow"),
                ("Val", "Val.arrow"),
                ("Test", "Test.arrow"),
            ):
                print(f"Writing {split_name} split.", flush=True)
                split_counts[split_name] = WriteSplit(
                    connection, split_name, args.output_root / filename
                )
            print("Writing adversarial evaluation split.", flush=True)
            adversarial_count = WriteAdversarial(
                connection, args.output_root / "Adv-Test.arrow"
            )
            print("Processing HateCheck evaluation data.", flush=True)
            hatecheck_count = ProcessHateCheck(args.output_root / "HateCheck.arrow")
        finally:
            connection.close()

    label_schema_path = args.maps_root / "Label-Schema.json"
    label_schema_path.write_text(
        json.dumps(BuildLabelSchema(), indent=2), encoding="utf-8"
    )
    WriteSummary(
        args.output_root / "Processing-Summary.json",
        counts,
        split_counts,
        hatecheck_count,
        adversarial_count,
    )
    print(f"Wrote processed artifacts to {args.output_root}")
    print(f"Wrote label schema to {label_schema_path}")


if __name__ == "__main__":
    Main()
