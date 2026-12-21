# calibragate-core

The statistics engine of [CalibraGate](https://github.com/Micky659/calibragate), packaged on its own for people who
want the estimator and decision rule inside their own eval harness:

- **calibrated pass rates**: prediction-powered inference (PPI++) that corrects an AI grader with a few human labels;
- **the decision rule**: non-inferiority with a margin, a floor and a receipt of its own error rates;
- **look-spending**: α is split across repeated looks at the same change, so re-running until green doesn't work.

Dependencies: `numpy` only. No CLI, no network, no file formats. The modules are the same source files as the main
package, copied at build time, so a verdict computed here matches `cg check` exactly.

```
pip install calibragate-core
```
