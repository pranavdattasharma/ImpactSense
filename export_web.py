"""Export the fitted LightGBM decision trees and the optional RMS forest for Pages."""
import gzip
import json
import shutil
import struct
from pathlib import Path
import engine
import shaking
import conversation
import guide

DEST=Path("docs")

def tree(t):
    if "leaf_value" in t:
        return t["leaf_value"]
    assert t["decision_type"]=="<="
    return [t["split_feature"],t["threshold"],tree(t["left_child"]),tree(t["right_child"])]

def export():
    pipeline,saved=engine.artifacts()
    models={"features":list(saved["features"]),"countries":conversation.COUNTRIES,
            "states":sorted(conversation.STATES),"help":guide.GUIDE}
    for name,model in [("v1",saved["model"].booster_),("v2",shaking.booster())]:
        dump=model.dump_model()
        models[name]=[tree(t["tree_structure"]) for t in dump["tree_info"]]
    with gzip.GzipFile(str(DEST/"trees.bin"),"wb",mtime=0) as z:
        z.write(json.dumps(models,separators=(",",":")).encode())
    # Each 16-byte node stores a feature, a right-child offset, and threshold or leaf.
    with gzip.GzipFile(str(DEST/"rms.bin"),"wb",mtime=0,compresslevel=3) as z:
        for estimator in pipeline.named_steps["impute_rms"].model_.estimators_:
            t=estimator.tree_
            z.write(struct.pack("<I",t.node_count))
            for i in range(t.node_count):
                if t.feature[i]<0:
                    z.write(struct.pack("<iid",-1,0,t.value[i,0,0]))
                else:
                    assert t.children_left[i]==i+1
                    z.write(struct.pack("<iid",t.feature[i],t.children_right[i],t.threshold[i]))
    for file in ("snapshot.json","brand.svg"):
        shutil.copyfile(file,DEST/file)

if __name__=="__main__":
    export()
