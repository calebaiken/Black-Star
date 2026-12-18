# Verification protocol before v3 implementation

The primary endpoint is false acceptance of an invalid claim. Both rates and counts
must be reported. A decision on an unconditional claim uses the following fixed policy.

* Accept only VERIFIED. Reject CONTRADICTED, INCOMPLETE_SOLUTION, EXTRANEOUS_SOLUTION,
  DOMAIN_VIOLATION and DIMENSIONALLY_INCONSISTENT.
* All other outcomes abstain, including conditional identities with unresolved obligations.
  Never score unknown truth as false. Partial evidence does not count as a proof.
* Correct/false acceptance denominators are all known valid/invalid examples respectively.
  False rejection uses all valid examples. Coverage is the decided fraction of known
  examples, selective accuracy is the correct fraction among decisions. Report abstention
  overall and on ungradable controls separately. Stratify by operation, difficulty and
  corruption. Report detailed outcomes, compute time, throughput and memory use.
  These rates describe a fixed challenge mix, with no probability interpretation.
* Claims refer to the declared domain, including singularities and piecewise endpoints.
  Equality of final lines cannot rescue an invalid derivation. A balance claim without
  exchanges requests conservation. In particular, a specified external torque does
  not license an angular momentum conservation law.
* The legacy comparator can score only identities and calculus requests in its own
  grammar. Unsupported requests are abstentions. Its primitive check does not establish
  generality of the integral. Record the difference in scope.

[Generator](examples/adversaries.py) uses independent arithmetic identities,
counterexamples, exact rational scale factors and stipulated physical conditions.
It never calls blackstar or SymPy. Each sampled parameter group contains paired valid
and corrupted claims and two ungradable controls. Fresh randomly sampled groups
and variable names are held back. The distribution deliberately shares templates.
The generator is public, so blinding is procedural and limited to individual
instances. No external hidden-test custodian or independent annotation is claimed.

[Commitment](results/v04/verification_freeze.json) records ordered case hashes and
a SHA-256 commitment to the locally generated 128-bit seed. Tune on the development
split only. Commit the verifier and scoring code before reading blind instances or
running the final evaluation. Publish the blind seed with the results. If a defect is
found after unblinding, retain the run and distinguish subsequent exploratory reruns.
