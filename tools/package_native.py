"""Create and verify an offline native distribution bundle (no installation)."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import platform
import subprocess
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED
from aethermind import __version__
from aethermind.native_backend import NativeBackend


def digest(data):
    return sha256(data).hexdigest()


def create(build,dist,out):
    names={"aethermind_native.dll","libaethermind_native.so","libaethermind_native.dylib"}
    libs=[p for p in Path(build).rglob("*") if p.name in names and p.is_file()]
    wheels=list(Path(dist).glob("aethermind-*.whl"))
    if len(libs)!=1 or len(wheels)!=1:
        raise ValueError("expected one native library and one wheel")
    lib,wheel=libs[0],wheels[0]
    if not wheel.name.startswith("aethermind-"+__version__+"-"):
        raise ValueError("wheel version mismatch")
    native=NativeBackend(lib)
    instructions=("Offline distribution: install the included wheel using python -m pip install --no-deps "
                  +wheel.name+"\nUse the extracted library explicitly with aethermind-fast search.db --native "
                  +lib.name+" and a new journal.\nVerify the source and artifact provenance before executing.\n"
                  +"Distributed under the MIT license. Research software; no intelligence or security certification claim.\n")
    payload={lib.name:lib.read_bytes(),wheel.name:wheel.read_bytes(),"INSTALL.txt":instructions.encode(),
             "LICENSE":(Path(__file__).resolve().parents[1]/"LICENSE").read_bytes()}
    manifest={"schema":1,"version":__version__,"native_abi":native.identity["abi"],
              "platform":platform.system(),"machine":platform.machine(),
              "source_commit":subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
              "files":{name:{"sha256":digest(data),"bytes":len(data)} for name,data in sorted(payload.items())}}
    payload["manifest.json"]=(json.dumps(manifest,sort_keys=True,indent=2)+"\n").encode()
    out=Path(out)
    out.parent.mkdir(parents=True,exist_ok=True)
    with ZipFile(out,"w") as archive:
        for name,data in sorted(payload.items()):
            info=ZipInfo(name,date_time=(1980,1,1,0,0,0))
            archive.writestr(info,data,compress_type=ZIP_DEFLATED,compresslevel=9)
    verify(out)
    return manifest


def verify(path):
    # This is integrity verification of trusted build artifacts, not signatures
    # or a general untrusted archive extractor. Never extract or execute here.
    with ZipFile(path) as archive:
        names=archive.namelist()
        if len(names)!=len(set(names)) or len(names)!=5 or "manifest.json" not in names:
            raise ValueError("invalid bundle layout")
        if any(Path(n).name!=n or "/" in n or chr(92) in n or n in (".","..") for n in names):
            raise ValueError("invalid bundle member name")
        if any(i.file_size>64*1024*1024 for i in archive.infolist()):
            raise ValueError("bundle member exceeds limit")
        manifest=json.loads(archive.read("manifest.json"))
        if manifest["schema"]!=1 or manifest["native_abi"]!=2 or set(manifest["files"])!=set(names)-{"manifest.json"} or "LICENSE" not in names:
            raise ValueError("invalid bundle manifest")
        for n,expected in manifest["files"].items():
            data=archive.read(n)
            if len(data)!=expected["bytes"] or digest(data)!=expected["sha256"]:
                raise ValueError("bundle content mismatch")
        return {"integrity":"verified","manifest":manifest}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build")
    parser.add_argument("--dist")
    parser.add_argument("--output",required=True)
    parser.add_argument("--verify",action="store_true")
    args=parser.parse_args()
    if args.verify:
        result=verify(args.output)
    else:
        if not args.build or not args.dist:
            parser.error("--build and --dist are required")
        result=create(args.build,args.dist,args.output)
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
