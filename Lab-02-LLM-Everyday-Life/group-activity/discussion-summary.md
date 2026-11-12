# Discussion Summary — TaskMate AI

**Group 5:** The Busy Student  
**Project:** TaskMate AI — *Key design choices, human-driven planning, and resource-efficient AI.*

---

## 1. Key Design Choices

| Challenge | Choice | Reason |
| :--- | :--- | :--- |
| **Scattered academic updates** | Accept many input formats (PDFs, LMS notes, screenshots) | Students should not have to manually copy and type every single assignment. |
| **Confusing deadlines** | Extract, then verify | Any date errors must be caught and confirmed by the student before scheduling. |
| **Too many competing tasks** | Show one useful next step | Reduces decision fatigue, cognitive overload, and last-minute panic. |
| **Study taking over personal life** | Show protected free-time blocks | Makes a balanced week visible, ensuring meals, rest, and hobbies are preserved. |
| **Unexpected schedule changes** | Suggest, then approve replans | Keeps students in complete control of their personal schedule. |

---

## 2. Using the LLM as a Development Partner

In this project, **I drove the entire planning, concept ideation, and feature prioritization myself**:
- I selected Group 5 based on my own everyday student experience with deadline clustering.
- I formulated the core workflow (document capture ➔ verification ➔ crunch warning ➔ milestone scheduling).
- I rejected generic AI-generated names (e.g. Runway, Syllabuddy, CrunchGuard) and named the product **TaskMate AI**.
- **Where the LLM was primarily used:** I leveraged Claude to brainstorm layout structures and generate the visual mock-up prototype screens ([`../screenshots/`](../screenshots/)), providing specific feedback to turn an initial basic UI into a clean, modern card-based interface.

---

## 3. Resource-Efficient AI Design

LLMs consume energy and compute on every invocation. To keep TaskMate AI practical, cost-effective, and environmentally sustainable, the product incorporates **six practical efficiency optimizations**:

```
┌────────────────────────────────────────────────────────────────────────┐
│                      SIX PRACTICAL OPTIMIZATIONS                       │
├────────────────────────────────────┬───────────────────────────────────┤
│ 01. Use AI Only When Needed        │ 02. Smallest Suitable Model       │
│ Use normal calendar logic & code   │ Use compact models for routine    │
│ for alarms, dates, and displays.   │ extraction; escalate if needed.   │
├────────────────────────────────────┼───────────────────────────────────┤
│ 03. Keep Requests Short            │ 04. Reuse Previous Results        │
│ Send relevant brief sections       │ Cache extracted tasks so static   │
│ rather than full 40-page handbooks.│ documents are not reprocessed.    │
├────────────────────────────────────┼───────────────────────────────────┤
│ 05. Update Only What Changed       │ 06. Efficient Inference           │
│ Regenerate the affected slot,      │ Employ quantized models and       │
│ not the entire semester schedule.  │ local on-device caches.           │
└────────────────────────────────────┴───────────────────────────────────┘
```

### Smart Routing Pipeline
- **Simple reminder / lecture schedule:** Standard deterministic calendar logic (Zero LLM compute).
- **Clear syllabus document:** Fast, lightweight language model for key-value extraction.
- **Ambiguous or conflicting instructions:** Stronger model reasoning + mandatory student confirmation.
