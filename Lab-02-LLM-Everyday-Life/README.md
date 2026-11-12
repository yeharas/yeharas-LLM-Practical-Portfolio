# Lab 02 — AI in Everyday Challenges

**Group 5: The Busy Student**  
**Proposed Product:** TaskMate AI  
**Author:** Alahapperuma Senarathna (`10967067`)  
**Completed:** Individually (see [`group-activity/group-members.md`](group-activity/group-members.md))

---

## 1. Objective

The objective of this laboratory session was to apply a Large Language Model (LLM) as a product-development partner to solve a genuine everyday challenge faced by university students. The task develops critical thinking, problem-solving, and practical prompt engineering by moving from problem definition to a complete product concept, target user persona, key feature set, visual prototype, and critical reflection.

---

## 2. Challenge chosen

**Group 5 — The Busy Student**
> *"University students need to balance lectures, assignments, group projects, studying, extracurricular activities, personal time, and deadlines. With so many things happening at once, important tasks can easily be forgotten or left until the last minute. Design a product that helps students organize and manage their time more effectively."*

**Why I chose this challenge:**  
As an undergraduate student, managing overlapping deadlines, group deliverables, and lectures across five to six modules is the single biggest day-to-day pressure I face. Clustered submission weeks ("crunch weeks") create significant stress when discovered too late. I wanted to design a solution that transforms scattered academic notices into a proactive, manageable plan.

---

## 3. How I used the LLM

I used **Claude (Anthropic)** via the `claude.ai` chat interface as an ideation and implementation sounding board, while retaining ownership of all key design decisions:

- **Concept Formulation:** I planned the core concept myself (syllabus extraction + crunch week forecasting + milestone scheduling). I asked the LLM to propose product directions (*DeadlineDrop*, *Flowday*, *CrunchGuard*) and combined the best elements of document ingestion and early workload warnings.
- **Product Naming:** The LLM suggested generic names (e.g., *Runway*, *Syllabuddy*, *CrunchGuard*). I rejected all of them and chose my own name: **TaskMate AI**, which is clean, friendly, and memorable.
- **Human Guardrails & Scope:** When the LLM proposed automated messaging for extension requests, I firmly restricted the feature to a **review-only draft generator** to protect student agency and privacy.
- **Visual Mock-up Generation:** I designed the 4-screen layout and instructed the LLM to generate the mock-up interfaces. When the initial version was visually weak, I provided specific design feedback (dark theme, card tiles, date badges, tab bar) to produce polished final screens.

Detailed process log: [`group-activity/discussion-summary.md`](group-activity/discussion-summary.md).

---

## 4. The product: TaskMate AI

**TaskMate AI** is an intelligent academic workload assistant that turns scattered course information into clear tasks and a balanced weekly timetable.

- **Target User:** Undergraduate students balancing multiple concurrent modules, group coursework, and personal commitments.
- **Core Value:** *"Information is not a plan."* Instead of manually creating to-do items, students upload their module outlines and briefs; TaskMate AI extracts confirmed deadlines, warns against crunch weeks two weeks in advance, and protects personal free time.
- **Six Key Features:**
  1. **Smart Academic Capture:** Accepts PDF briefs, LMS announcements, and timetable screenshots into a single hub.
  2. **Smart Task Extraction & Verification:** The LLM extracts submission deadlines and weightings; a mandatory human confirmation step verifies dates before saving.
  3. **AI Priorities & Milestones:** Decomposes large assignments into staged steps (research, outline, draft, review) scheduled around lecture hours.
  4. **Balanced Timetable & Crunch Radar:** A color-coded calendar combining study blocks with protected personal time, featuring early alerts for congested deadline weeks.
  5. **Adaptive Rescheduling:** Suggests revised study slots when lectures move or tasks are missed, without encroaching on personal rest time.
  6. **Group Project Support & Message Drafter:** Tracks group milestones and drafts check-in messages for the student to review and send manually.

Detailed product specifications: [`group-activity/activity-outcomes.md`](group-activity/activity-outcomes.md).

---

## 5. Visual prototype

The visual prototype is documented across four mobile application screens located in [`screenshots/`](screenshots/):

| Screen | Description & Key Functionality | Screenshot File |
| :--- | :--- | :---: |
| **Screen 1: Syllabus Drop** | Upload zone for module outlines, coursework briefs, and timetable screenshots | [01_Syllabus_Drop.png](screenshots/01_Syllabus_Drop.png) |
| **Screen 2: Confirm Deadlines** | Human-in-the-loop verification of extracted dates, weights, and flags | [02_Confirm_Deadlines.png](screenshots/02_Confirm_Deadlines.png) |
| **Screen 3: Crunch Radar** | Weekly workload distribution chart highlighting congested submission weeks | [03_Crunch_Radar.png](screenshots/03_Crunch_Radar.png) |
| **Screen 4: Task Breakdown** | Deconstructed milestones, effort estimates, and review-only message drafting | [04_Task_Breakdown.png](screenshots/04_Task_Breakdown.png) |

---

## 6. Observations

- **Human Leadership is Indispensable:** The LLM is effective at rapid brainstorming and code generation, but lacks authentic student context. Problem definition, feature pruning, and naming all required human judgment.
- **Iterative Feedback Loop:** First-turn outputs from an LLM are often generic or visually basic. Achieving a high-quality prototype required specific, targeted critique and multiple iterations.
- **Product Risks & Verification:** LLMs can misread dates or confuse submission formats from complex PDFs. A mandatory human confirmation step is critical to ensure trust.
- **Resource-Efficient AI:** Practical product design must minimize unnecessary computation. Standard calendar logic handles alarms and dates at zero cost, reserving LLM compute strictly for parsing unstructured documents.

---

## 7. Learning Outcomes

- Gained practical experience utilizing an LLM as a structured co-development partner for ideation, concept testing, and UI generation.
- Learned how to transform a vague everyday challenge into a structured, human-centered product architecture.
- Identified the architectural boundary between where generative AI adds genuine value versus where deterministic logic and human oversight are essential.
- Developed critical evaluation skills, learning to steer, constrain, and refine AI outputs rather than accepting default generations passively.
