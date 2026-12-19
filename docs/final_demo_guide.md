# Final Demonstration Guide — Multi-Agent RAG Assistant

## 1. Prerequisites & Startup
1. Activate the virtual environment and start the FastAPI server:
   ```powershell
   .venv\Scripts\Activate.ps1
   uvicorn app.main:app --reload
   ```
2. Open **http://127.0.0.1:8000/** in Google Chrome or Microsoft Edge (recommended for Web Speech API voice features).

## 2. Step-by-Step Demo Walkthrough

### Step 1: Ingest Three Knowledge Domains (`Add documents` tab)
1. Enter domain `education` and upload `sample_data/education/education_policy.txt` -> click **Index documents**.
2. Enter domain `business` and upload `sample_data/business/employee_handbook.txt` -> click **Index documents**.
3. Enter domain `healthcare` and upload `sample_data/healthcare/clinic_patient_guide.txt` -> click **Index documents**.
4. Open **Document library** (`03`) to confirm all three domains and files are indexed.

### Step 2: Factual, Procedural & Comparative Queries + Response Transparency
1. Switch to **Ask a question** (`02`).
2. Run a factual query: `"What is the minimum attendance requirement?"` (Education).
   - Point out the grounded answer with `[education_policy.txt, passage 1]`, confidence badge, and **Response Transparency & Evidence** panel.
   - Click the inline citation pill `[education_policy.txt, passage 1]` to highlight and jump to the chunk card.
3. Run a procedural query: `"How do patients submit a prescription refill request?"` (Healthcare).
   - Show the numbered step-by-step grounded answer.
4. Run a comparative query: `"Compare annual leave with the purchase request approval process."` (Business).

### Step 3: Clarification Agent (Ambiguous & Multi-Part Queries)
1. Submit `"What is the policy?"` (with domain set to *All domains*).
2. Show the **Clarification needed** card with targeted domain options.
3. Click an option (e.g., *Student attendance requirements (Education)*) and confirm the refined query executes retrieval and returns a cited answer.

### Step 4: Multi-Turn Conversation Memory & Cross-Domain Switching
1. Ask `"What is the minimum attendance requirement?"` -> then follow up with `"What about medical exceptions?"` without repeating "attendance". Show the `Used memory context` pill and `Resolved:` query.
2. Switch domains in the same conversation by asking `"How many days of annual leave do employees receive?"` -> then follow up with `"How do I request it?"` -> confirm business context is used without education leakage.
3. Click **New conversation** to demonstrate session reset (`DELETE /sessions/{id}`).

### Step 5: Voice Input & Text-to-Speech
1. Click **🎙 Start voice**, speak *"How far in advance must clinic appointments be canceled?"*, and show live transcription in the text box before searching.
2. Click **Search documents**, then use **🔊 Read aloud**, **⏸ Pause**, **▶ Resume**, **■ Stop**, voice selector, and speed control (or toggle **Auto-read answer**).

### Step 6: Analytics & Knowledge Gap Detection (`Analytics & gaps` tab)
1. Ask two unanswered questions in `healthcare`:
   - `"What is the dental insurance coverage limit for orthodontics?"`
   - `"What is the dental coverage limit for braces?"`
2. Confirm the Response Transparency Panel displays the **Insufficient supporting evidence** notice (showing candidates evaluated vs. threshold).
3. Switch to **Analytics & gaps** (`04`):
   - Review KPI cards (Total queries, Clarification rate, Unanswered/Low confidence, Knowledge gaps).
   - Show the clustered **HIGH severity** knowledge gap in `healthcare` (`dental limit coverage brace`, 2 queries) with its recommendation.
   - Test filtering by **Domain**, **Status**, **Confidence**, and **Group by** dropdowns.
