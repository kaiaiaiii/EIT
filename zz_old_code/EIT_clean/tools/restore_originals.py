"""Restore every original file (including duplicate paths) from the deduplicated archive."""
from pathlib import Path
import argparse
import csv
import hashlib
import zipfile


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination',help='New directory; must not exist')
    args=parser.parse_args()
    root=Path(__file__).resolve().parents[1]
    destination=Path(args.destination).resolve();destination.mkdir(parents=True,exist_ok=False)
    with (root/'docs/inventory.csv').open(newline='') as stream, zipfile.ZipFile(root/'originals_deduplicated.zip') as archive:
        for row in csv.DictReader(stream):
            path=(destination/row['source']).resolve()
            if not path.is_relative_to(destination):raise ValueError('Invalid archive path')
            data=archive.read(row['original_archive_member'])
            if hashlib.sha256(data).hexdigest()!=row['sha256']:raise ValueError('Checksum mismatch: '+row['source'])
            path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(data)
    print(destination)

if __name__=='__main__':main()
