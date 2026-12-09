"""Download public assets for local Vietnamese text encoding."""
import os
import json
from pathlib import Path
import shutil
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parent / 'assets'
PHOBERT_REVISION = '01daacda68afe13d83023d16ec647239e344a1e6'


def download(url, path):
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.part')
    with urllib.request.urlopen(url, timeout=120) as source, temporary.open('wb') as output:
        shutil.copyfileobj(source, output)
    temporary.replace(path)


if __name__ == '__main__':
    from huggingface_hub import snapshot_download

    os.environ['HF_HUB_DISABLE_XET'] = '1'
    snapshot_download('vinai/phobert-base', revision=PHOBERT_REVISION, local_dir=ROOT/'phobert-base',
                      allow_patterns=['config.json', 'vocab.txt', 'bpe.codes', 'pytorch_model.bin',
                                      'tokenizer_config.json', 'special_tokens_map.json'])
    print('PhoBERT downloaded', flush=True)
    repo = 'https://raw.githubusercontent.com/vncorenlp/VnCoreNLP/master/'
    for name in ['VnCoreNLP-1.2.jar', 'models/wordsegmenter/vi-vocab',
                 'models/wordsegmenter/wordsegmenter.rdr']:
        download(repo + name, ROOT/'vncorenlp'/name)
    java_exists = any((ROOT/'java').glob('*win_x64/bin/server/jvm.dll'))
    if os.name == 'nt' and not shutil.which('java') and not java_exists:
        archive = ROOT/'java17-x64.zip'
        endpoint = ('https://api.azul.com/metadata/v1/zulu/packages/?java_version=17'
                    '&os=windows&arch=x64&archive_type=zip&java_package_type=jre'
                    '&javafx_bundled=false&release_status=ga&latest=true')
        with urllib.request.urlopen(endpoint, timeout=60) as response:
            packages = json.load(response)
        package_url = next(package['download_url'] for package in packages if 'win_x64' in package['download_url'])
        download(package_url, archive)
        destination = (ROOT/'java').resolve()
        with zipfile.ZipFile(archive) as package:
            if any(not (destination/member).resolve().is_relative_to(destination) for member in package.namelist()):
                raise ValueError('Unexpected path in Java archive')
            package.extractall(destination)
    print('VnCoreNLP assets downloaded', flush=True)
