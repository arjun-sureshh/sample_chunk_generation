# VLM Benchmarking Pipeline - Documentation Index

## 📖 Quick Navigation

Choose the documentation based on your needs:

### 🚀 **Just Get Started? Read This First**
- **[QUICKREF.md](QUICKREF.md)** (2 min read) - One-page quick reference card
- **[GETTING_STARTED.md](GETTING_STARTED.md)** (5 min read) - Step-by-step guide with examples

### 📋 **Step-by-Step Workflow**
- **[WORKFLOW.md](WORKFLOW.md)** - Detailed workflow from setup to results

### 🏗️ **Understand the Architecture**
- **[PIPELINE_OVERVIEW.md](PIPELINE_OVERVIEW.md)** - Complete architecture, components, data flow
- **[README.md](README.md)** - Comprehensive documentation with all details

### 🎯 **Common Scenarios**
| Goal | Document |
|------|----------|
| Quick benchmark (5 min) | GETTING_STARTED.md → Scenario 1 |
| Low memory system | GETTING_STARTED.md → Scenario 2 |
| Comprehensive analysis | GETTING_STARTED.md → Scenario 3 |
| Test new model | GETTING_STARTED.md → Scenario 4 |
| Understand pipeline | PIPELINE_OVERVIEW.md |
| Reference card | QUICKREF.md |

---

## 📚 Documentation Files

### 1. **QUICKREF.md** - Quick Reference Card
**Use when**: You need a quick answer or command
**Length**: 1 page
**Contents**:
- One-time setup
- 3 main commands (extract, benchmark, report)
- Configuration snippets
- Metrics explained
- Troubleshooting quick fixes
- File locations
- Typical performance values

**Best for**: Quick lookup, printing, keeping on hand while working

---

### 2. **GETTING_STARTED.md** - Beginner's Guide
**Use when**: You're starting the pipeline for the first time
**Length**: 5-10 minutes reading
**Contents**:
- 5-minute quick start
- Configuration customization examples
- Expected output samples
- Troubleshooting with solutions
- Hardware requirements
- Common scenarios with step-by-step instructions
- Success checklist

**Best for**: First-time users, setup validation

---

### 3. **WORKFLOW.md** - Step-by-Step Workflow
**Use when**: You want to understand what each step does
**Length**: ~20 lines of shell commands + explanations
**Contents**:
- Complete workflow from start to finish
- Purpose of each step
- Input/output of each stage
- Configuration examples
- Performance tips
- Troubleshooting guide

**Best for**: Following along step-by-step, understanding the process

---

### 4. **PIPELINE_OVERVIEW.md** - Architecture & Design
**Use when**: You want to understand how the system works
**Length**: Detailed technical documentation
**Contents**:
- Architecture diagram (ASCII art)
- Detailed component descriptions
- Data flow examples
- Configuration examples
- Memory usage details
- Performance metrics explained
- Optimization insights
- File structure overview

**Best for**: Developers, integration, understanding design decisions

---

### 5. **README.md** - Complete Documentation
**Use when**: You need comprehensive reference material
**Length**: Full technical documentation
**Contents**:
- Overview with architecture diagram
- 6 component descriptions (detailed)
- Configuration parameters
- Quick start guide
- Example results
- Hardware requirements (with tables)
- Memory usage guide
- Performance tips
- Troubleshooting (with solutions)
- File structure
- How to extend the pipeline
- Integration with existing systems
- References

**Best for**: Comprehensive reference, troubleshooting, configuration tuning

---

## 🎓 Recommended Reading Path

### Beginner (First Time)
1. **QUICKREF.md** (2 min) - Get overview
2. **GETTING_STARTED.md** (10 min) - Run your first benchmark
3. Reference **QUICKREF.md** while working

### Intermediate (Custom Configuration)
1. **QUICKREF.md** - Quick setup
2. **GETTING_STARTED.md** - Run pipeline
3. **README.md** - Configuration tuning section
4. Edit `pipeline_config.py` and re-run

### Advanced (Understanding System)
1. **PIPELINE_OVERVIEW.md** - Architecture deep-dive
2. **README.md** - All details
3. Review actual Python code for fine-grained understanding
4. Extend the pipeline with custom components

### For Troubleshooting
1. **QUICKREF.md** → Troubleshooting section
2. **GETTING_STARTED.md** → Troubleshooting section
3. **README.md** → Troubleshooting section (most detailed)

---

## 📂 Python Code Files

### Core Pipeline Components
| File | Purpose | When to Read |
|------|---------|--------------|
| `pipeline_config.py` | Central configuration | Customize benchmark parameters |
| `frame_extractor.py` | Extract frames from videos | Understand frame extraction |
| `segment_builder.py` | Group frames into batches | Understand segmentation |
| `vlm_processor_segment.py` | VLM inference | Understand model loading & inference |
| `benchmark_runner.py` | Main orchestrator | Understand workflow automation |
| `benchmark_metrics.py` | Metrics definitions | Understand metric calculations |
| `report_generator.py` | Report & charts | Understand output generation |

### Supporting Files
| File | Purpose |
|------|---------|
| `__init__.py` | Package initialization |
| `config.yaml` | Legacy YAML config (superseded) |
| `results.csv` | Output: Raw benchmark results |

---

## 🔄 Typical Workflow with Docs

```
START HERE
    ↓
Read QUICKREF.md (2 min)
    ↓
Read GETTING_STARTED.md (10 min)
    ↓
Create videos/ and add files
    ↓
Run: python -m benchmark.frame_extractor
    ↓
Run: python -m benchmark.benchmark_runner
    ↓
Run: python -m benchmark.report_generator
    ↓
Read results in benchmark_report.md
    ↓
Need custom config?
    → Yes: Read README.md Config section
    → No: Done!
```

---

## ❓ Find Documentation by Question

| Question | Answer In |
|----------|-----------|
| How do I get started? | GETTING_STARTED.md |
| What commands do I run? | QUICKREF.md or WORKFLOW.md |
| How long does it take? | QUICKREF.md or GETTING_STARTED.md |
| I have limited VRAM, what should I do? | GETTING_STARTED.md Scenario 2 |
| How do I customize configuration? | GETTING_STARTED.md or README.md |
| What do the metrics mean? | QUICKREF.md or PIPELINE_OVERVIEW.md |
| How does the pipeline work? | PIPELINE_OVERVIEW.md |
| Where are my results? | QUICKREF.md or GETTING_STARTED.md |
| My benchmark failed, what now? | QUICKREF.md or README.md troubleshooting |
| Can I add a new model? | README.md Extending Pipeline section |
| How is this integrated with main pipeline? | PIPELINE_OVERVIEW.md or README.md |

---

## 📊 Documentation Features Comparison

| Feature | QUICKREF | GETTING_STARTED | WORKFLOW | PIPELINE_OVERVIEW | README |
|---------|----------|-----------------|----------|------------------|--------|
| Quick lookup | ✓✓✓ | ✓ | ✓ | ✗ | ✗ |
| First-time setup | ✓✓ | ✓✓✓ | ✓✓ | ✗ | ✓ |
| Step-by-step | ✗ | ✓✓✓ | ✓✓✓ | ✓ | ✓ |
| Architecture | ✗ | ✗ | ✓ | ✓✓✓ | ✓ |
| Configuration | ✓ | ✓✓ | ✓ | ✗ | ✓✓✓ |
| Troubleshooting | ✓ | ✓✓ | ✓ | ✗ | ✓✓✓ |
| Performance tips | ✓ | ✓ | ✓ | ✓ | ✓✓✓ |
| Code details | ✗ | ✗ | ✗ | ✓ | ✓✓✓ |
| Examples | ✗ | ✓✓✓ | ✓✓ | ✓ | ✓✓ |
| Dense reference | ✗ | ✗ | ✗ | ✓✓ | ✓✓✓ |

*(✓✓✓ = best choice, ✓✓ = good choice, ✓ = has info, ✗ = not included)*

---

## 🎯 Time Estimates

| Document | Reading Time | Covers |
|----------|--------------|--------|
| QUICKREF.md | 2 min | Quick reference, commands, basic troubleshooting |
| GETTING_STARTED.md | 10 min | Setup, examples, scenarios, full workflow |
| WORKFLOW.md | 5 min | Step-by-step with explanations |
| PIPELINE_OVERVIEW.md | 20 min | Architecture, components, data flow, design |
| README.md | 30 min | Complete reference, all details |

**Total recommended reading: 30-60 minutes** (depending on depth needed)

---

## 💡 Tips for Using Documentation

1. **Start with QUICKREF.md** - Get the essential commands in 2 minutes
2. **Use Ctrl+F** - Search for specific keywords in each document
3. **Print QUICKREF.md** - Keep it handy while working
4. **Skim section headers** - Most docs have clear structure
5. **Examples section** - Most practical information is in examples
6. **Troubleshooting** - Consult when things go wrong

---

## 📞 Support References

### Built-in Documentation
- Check relevant document above
- Search for your keyword/problem
- Review troubleshooting section

### Code Comments
- Python files have inline comments
- Check function docstrings
- Review configuration options

### Fallback
1. Review PIPELINE_OVERVIEW.md for design
2. Review README.md for comprehensive reference
3. Check Python source code directly

---

## 🔄 Keep Documentation Updated

If you extend the pipeline:
1. Update **WORKFLOW.md** with new steps
2. Update **README.md** Extending Pipeline section
3. Update **GETTING_STARTED.md** with new scenarios
4. Update **QUICKREF.md** with new commands

---

## 📝 Last Updated
See individual documents for last update date.

**Quick Links**:
- [QUICKREF.md](QUICKREF.md) - 1-page reference
- [GETTING_STARTED.md](GETTING_STARTED.md) - Setup guide
- [README.md](README.md) - Full documentation

---

**Choose your path above and start exploring! 🚀**
