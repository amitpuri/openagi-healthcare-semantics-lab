"""Policy Plane: RBAC/ABAC, semantic labels, hash-chained action log, PROV-O receipts."""
from openagi_lab.display import banner, sub
from openagi_lab.runtime import Runtime

rt = Runtime.build()
banner("POLICY PLANE: security & audit")
sub("Same patient (P0003, care team: dr_chen + nurse_kim), different principals")
for uid in ("dr_chen", "nurse_kim", "dr_rao", "res_lee"):
    out = rt.patients.summary(rt.policy.principal(uid), "P0003")
    if out["allowed"]:
        print(f"  {uid:10} ALLOW conditions={[c['label'] for c in out['conditions']]} "
              f"meds={[m['label'] for m in out['medications']]} redactions={out['redactions']}")
    else:
        print(f"  {uid:10} DENY  ({out['reason']})")

sub("Action layer: who may order a lab?")
for uid, pid in (("dr_rao", "P0002"), ("dr_chen", "P0002"), ("nurse_kim", "P0001")):
    r = rt.actions.order_lab_test(rt.policy.principal(uid), pid, "hc:HbA1c")
    print(f"  {uid:10} -> {r.get('order_id') or r['problems']}")

sub("Immutable action log (hash chain)")
for e in rt.audit.entries:
    print(f"  #{e['seq']} {e['user']:9} {e['action']:15} {'ALLOW' if e['allowed'] else 'DENY ':5} {e['hash'][:12]}")
print("  chain verifies:", rt.audit.verify())
rt.audit.entries[2]["allowed"] = True            # an attacker rewrites history: flips DENY -> ALLOW on entry #3
print("  after tampering with entry #3 (index, first bad):", rt.audit.verify())

sub("PROV-O receipt for entry #1")
print(rt.receipts.receipt_turtle(rt.audit.entries[0], rt.ontology.version))
