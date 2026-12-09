import hashlib, json, os, pathlib, urllib.request
from datetime import datetime, timezone

Root = pathlib.Path(__file__).resolve().parents[1]
RawRoot = Root / 'Data' / 'Raw'
ManifestPath = RawRoot / 'Download-Manifest.json'
ProgressIntervalBytes = 32 * 1024 * 1024

Assets = [
    {
        'Dataset': 'Civil Comments',
        'License': 'CC0-1.0',
        'Citation': 'https://huggingface.co/datasets/google/civil_comments',
        'Path': 'Civil-Comments/train-00000-of-00002.parquet',
        'URL': 'https://huggingface.co/datasets/google/civil_comments/resolve/main/data/train-00000-of-00002.parquet',
        'Size': 193527147,
        'HashAlgorithm': 'sha256',
        'Hash': 'c20f01c3aecbdd942886cacb0ee67e995df33bc712a622fde75927ed3d6ccefe'
    },
    {
        'Dataset': 'Civil Comments',
        'License': 'CC0-1.0',
        'Citation': 'https://huggingface.co/datasets/google/civil_comments',
        'Path': 'Civil-Comments/train-00001-of-00002.parquet',
        'URL': 'https://huggingface.co/datasets/google/civil_comments/resolve/main/data/train-00001-of-00002.parquet',
        'Size': 186778090,
        'HashAlgorithm': 'sha256',
        'Hash': 'a76af69d7b24758bc38b196bc422d4767935c1dd7d3c1465554649c546d99ccb'
    },
    {
        'Dataset': 'Civil Comments',
        'License': 'CC0-1.0',
        'Citation': 'https://huggingface.co/datasets/google/civil_comments',
        'Path': 'Civil-Comments/validation-00000-of-00001.parquet',
        'URL': 'https://huggingface.co/datasets/google/civil_comments/resolve/main/data/validation-00000-of-00001.parquet',
        'Size': 20955569,
        'HashAlgorithm': 'sha256',
        'Hash': '2e0eb65474e7e1290df8689fc93eea783160c898c09ae15382c0a9662367bd03'
    },
    {
        'Dataset': 'Civil Comments',
        'License': 'CC0-1.0',
        'Citation': 'https://huggingface.co/datasets/google/civil_comments',
        'Path': 'Civil-Comments/test-00000-of-00001.parquet',
        'URL': 'https://huggingface.co/datasets/google/civil_comments/resolve/main/data/test-00000-of-00001.parquet',
        'Size': 20800265,
        'HashAlgorithm': 'sha256',
        'Hash': '410f803ff161e7c4ba005db7de5b444cac413f4861bf056b0fd69d670d75aa08'
    },
    {
        'Dataset': 'Measuring Hate Speech',
        'License': 'CC-BY-4.0',
        'Citation': 'https://huggingface.co/datasets/ucberkeley-dlab/measuring-hate-speech',
        'Path': 'Measuring-Hate-Speech/measuring-hate-speech.parquet',
        'URL': 'https://huggingface.co/datasets/ucberkeley-dlab/measuring-hate-speech/resolve/main/measuring-hate-speech.parquet',
        'Size': 14123673,
        'HashAlgorithm': 'sha256',
        'Hash': '6819525ce61bc24344df9fc3f7bf48270b31038273cc27c67fc225b51433b0e1'
    },
    {
        'Dataset': 'CAD',
        'License': 'CC-BY-4.0',
        'Citation': 'https://doi.org/10.5281/zenodo.4881008',
        'Path': 'CAD/data.zip',
        'URL': 'https://zenodo.org/api/records/4881008/files/data.zip/content',
        'Size': 9941773,
        'HashAlgorithm': 'md5',
        'Hash': '63091d7a48bac5666e818fefed1f6575'
    },
    {
        'Dataset': 'HateCheck',
        'License': 'CC-BY-4.0',
        'Citation': 'https://huggingface.co/datasets/Paul/hatecheck',
        'Path': 'HateCheck/test.csv',
        'URL': 'https://huggingface.co/datasets/Paul/hatecheck/resolve/main/test.csv',
        'Size': 652140,
        'HashAlgorithm': 'git-sha1',
        'Hash': '3765025e4ead89ecbb56bd7e80a5da351346c5d1',
        'HeldOut': True
    }
]


def NewHasher(Algorithm, Size):
    if Algorithm == 'git-sha1':
        Hasher = hashlib.sha1()
        Hasher.update(f'blob {Size}\0'.encode('ascii'))
        return Hasher
    return hashlib.new(Algorithm)


def HashFile(Path, Algorithm, Size):
    Hasher = NewHasher(Algorithm, Size)
    Processed = 0
    NextReport = ProgressIntervalBytes
    print(f'Verifying {Path.name} ({Size / (1024 ** 2):.1f} MiB).', flush=True)
    with Path.open('rb') as File:
        while Chunk := File.read(1024 * 1024):
            Hasher.update(Chunk)
            Processed += len(Chunk)
            if Processed >= NextReport or Processed == Size:
                print(
                    f'Verification {Path.name}: {Processed / (1024 ** 2):.1f}/{Size / (1024 ** 2):.1f} MiB',
                    flush=True
                )
                NextReport += ProgressIntervalBytes
    return Hasher.hexdigest()


def DownloadAsset(Asset):
    Target = RawRoot / Asset['Path']
    Target.parent.mkdir(parents = True, exist_ok = True)
    if Target.exists() and Target.stat().st_size == Asset['Size']:
        if HashFile(Target, Asset['HashAlgorithm'], Asset['Size']) == Asset['Hash']:
            return Target, 'verified existing'

    print(
        f'Downloading {Asset["Dataset"]}: {Target.relative_to(Root)} '
        f'({Asset["Size"] / (1024 ** 2):.1f} MiB)',
        flush=True
    )
    Partial = Target.with_name(Target.name + '.part')
    Hasher = NewHasher(Asset['HashAlgorithm'], Asset['Size'])
    Downloaded = 0
    NextReport = ProgressIntervalBytes
    try:
        Request = urllib.request.Request(
            Asset['URL'],
            headers = {'User-Agent': 'CARE-Data-Downloader/1.0'}
        )
        with urllib.request.urlopen(Request, timeout = 120) as Response:
            with Partial.open('wb') as File:
                while Chunk := Response.read(1024 * 1024):
                    File.write(Chunk)
                    Hasher.update(Chunk)
                    Downloaded += len(Chunk)
                    if Downloaded >= NextReport or Downloaded == Asset['Size']:
                        print(
                            f'Download {Target.name}: {Downloaded / (1024 ** 2):.1f}/{Asset["Size"] / (1024 ** 2):.1f} MiB',
                            flush=True
                        )
                        NextReport += ProgressIntervalBytes
        if Downloaded != Asset['Size']:
            raise ValueError(f'{Asset["Dataset"]}: expected {Asset["Size"]} bytes, got {Downloaded}')
        if Hasher.hexdigest() != Asset['Hash']:
            raise ValueError(f'{Asset["Dataset"]}: checksum mismatch for {Asset["Path"]}')
        os.replace(Partial, Target)
    finally:
        if Partial.exists():
            Partial.unlink()
    return Target, 'downloaded and verified'


def Main():
    RawRoot.mkdir(parents = True, exist_ok = True)
    Results = []
    for Asset in Assets:
        Path, Status = DownloadAsset(Asset)
        print(f'{Status}: {Asset["Dataset"]} -> {Path.relative_to(Root)}', flush=True)
        Results.append({
            'Dataset': Asset['Dataset'],
            'License': Asset['License'],
            'Citation': Asset['Citation'],
            'Path': Asset['Path'].replace(os.sep, '/'),
            'URL': Asset['URL'],
            'Bytes': Asset['Size'],
            'HashAlgorithm': Asset['HashAlgorithm'],
            'Hash': Asset['Hash'],
            'HeldOut': Asset.get('HeldOut', False)
        })
    Manifest = {
        'Project': 'CARE: Context-Aware Risk Evaluation',
        'DownloadedAt': datetime.now(timezone.utc).isoformat(),
        'Assets': Results
    }
    ManifestPath.write_text(json.dumps(Manifest, indent = 2), encoding = 'utf-8')
    print(f'Wrote {ManifestPath.relative_to(Root)}')


if __name__ == '__main__':
    Main()
