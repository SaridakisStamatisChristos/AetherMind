"""Validate and collect trusted, qualified native distribution artifacts."""
from hashlib import sha256
import json
from pathlib import Path
import shutil
import sys
from zipfile import ZipFile
from tomllib import loads

VERSION="1.2.0"


def require(condition,message):
    if not condition:
        raise ValueError(message)


def main():
    source=sys.argv[1]
    require(len(source)==40 and all(c in "0123456789abcdef" for c in source),"invalid commit")
    require(loads(Path("pyproject.toml").read_text())["project"]["version"]==VERSION,"version mismatch")
    output=Path("release-assets")
    output.mkdir(exist_ok=False)
    for os,platform,library in (("ubuntu-latest","Linux","libaethermind_native.so"),("windows-latest","Windows","aethermind_native.dll")):
        for py in ("3.13","3.14"):
            root=Path("incoming")/f"{os}-{py}"
            bundles=list(root.rglob("native-candidate.zip"))
            require(len(bundles)==1,"missing or duplicate bundle")
            with ZipFile(bundles[0]) as z:
                names=z.namelist()
                require(len(names)==5 and len(set(names))==5 and "manifest.json" in names,"invalid archive layout")
                require(all(i.file_size<=64*1024*1024 for i in z.infolist()),"oversized member")
                manifest=json.loads(z.read("manifest.json"))
                require(manifest["schema"]==1 and manifest["version"]==VERSION and manifest["native_abi"]==2,"version/ABI mismatch")
                require(manifest["source_commit"]==source and manifest["platform"]==platform,"artifact provenance mismatch")
                require(manifest["machine"].lower() in ("amd64","x86_64"),"unexpected architecture")
                expected={library,f"aethermind-{VERSION}-py3-none-any.whl","INSTALL.txt","LICENSE"}
                require(set(names)==expected|{"manifest.json"} and set(manifest["files"])==expected,"unexpected members")
                for name in expected:
                    data=z.read(name)
                    metadata=manifest["files"][name]
                    require(len(data)==metadata["bytes"] and sha256(data).hexdigest()==metadata["sha256"],"member digest mismatch")
                require(z.read("LICENSE")==Path("LICENSE").read_bytes(),"license mismatch")
            shutil.copyfile(bundles[0],output/f"aethermind-{VERSION}-{platform.lower()}-x86_64-py{py}.zip")
            results=list(root.rglob("native-qualification.json"))
            require(len(results)==1,"missing native qualification report")
            require(json.loads(results[0].read_text())["metric_parity"]=="passed","metric parity missing")
            shutil.copyfile(results[0],output/f"native-{platform.lower()}-py{py}.json")
    for folder,name in (("scaling","scaling.json"),("quality","coverage.json"),("quality","mutation-results.json")):
        paths=list((Path("incoming")/folder).rglob(name))
        require(len(paths)==1,"missing qualification report")
        shutil.copyfile(paths[0],output/name)
    scaling=json.loads((output/"scaling.json").read_text())
    require(scaling["stress"]["replay"]["replay"]=="verified","stress replay missing")
    mutants=json.loads((output/"mutation-results.json").read_text())["mutants"]
    require(len(mutants)==8 and all(m["killed"] for m in mutants),"mutation gate missing")
    sums="".join(f"{sha256(p.read_bytes()).hexdigest()}  {p.name}\n" for p in sorted(output.iterdir()))
    (output/"SHA256SUMS").write_text(sums,encoding="ascii")
    print(sums)


if __name__=="__main__":
    main()
