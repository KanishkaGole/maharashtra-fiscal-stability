import os
import json
import pickle
import faiss
import numpy as np
from google import genai
from google.genai import types

class MaharashtraFiscalCopilot:
    def __init__(self, index_dir="faiss_index", api_key=None, model_name="gemini-3.5-flash-lite"):
        self.index = faiss.read_index(os.path.join(index_dir, "mh_fiscal.index"))
        with open(os.path.join(index_dir, "chunks_meta.pkl"), "rb") as f:
            self.chunks = pickle.load(f)

        with open("atsa_forecasts.json", "r") as f:
            self.atsa_data = json.load(f)
        with open("ba_multipliers.json", "r") as f:
            self.ba_data = json.load(f)

        self.client = genai.Client(api_key=api_key or os.environ.get("GOOGLE_API_KEY"))
        self.model_name = model_name

    def retrieve(self, query, top_k=4):
        res = self.client.models.embed_content(
            model="gemini-embedding-001",
            contents=query
        )
        q_emb = np.array(res.embeddings[0].values, dtype="float32")
        q_emb = (q_emb / np.linalg.norm(q_emb)).reshape(1, -1)

        # Dynamically truncate or pad to match the index dimension if needed
        idx_dim = self.index.d
        if q_emb.shape[1] != idx_dim:
            if q_emb.shape[1] > idx_dim:
                q_emb = q_emb[:, :idx_dim]
            else:
                padded = np.zeros((1, idx_dim), dtype="float32")
                padded[0, :q_emb.shape[1]] = q_emb[0]
                q_emb = padded
            q_emb = q_emb / np.linalg.norm(q_emb)

        scores, indices = self.index.search(q_emb, top_k)
        results = []
        for idx, score in zip(indices[0], scores[0]):
            if idx != -1:
                item = self.chunks[idx].copy()
                item["score"] = round(float(score), 3)
                results.append(item)
        return results

    def _format_context(self, retrieved_chunks):
        doc_context = "\n\n".join([
            f"[Source: {c['doc_name']} | Page {c['page_num']}]: {c['text']}"
            for c in retrieved_chunks
        ])
        quant_summary = (
            f"VERIFIED PHASE-2 ECONOMETRIC MODEL OUTPUTS:\n"
            f"- 2026-27 BE Total Expenditure: ₹7,69,467 Cr | Revenue Deficit: ₹40,552 Cr | Debt: ₹11.02 Lakh Cr (~18.3%-20.3% GSDP)\n"
            f"- Ladaki Bahin Yojana: ₹26,500 Cr (down 31% from ₹38,310 Cr RE) | Farm Debt Waiver: ₹35,000 Cr | Power Subsidy: ₹21,500 Cr\n"
            f"- Capex Multiplier: {self.ba_data['multipliers']['capex_multiplier']}x vs. Subsidy Multiplier: {self.ba_data['multipliers']['subsidy_multiplier']}x\n"
            f"- Net GSDP Gain per ₹1,000 Cr shifted from Subsidies to Capex: +₹{self.ba_data['multipliers']['net_gsdp_gain_per_1000cr_shift']} Cr\n"
            f"- 2030-31 Debt-to-GSDP Scenarios: Baseline FRBM = {self.atsa_data['debt_to_gsdp_scenarios']['baseline_frbm'][-1]}%, "
            f"High Subsidy Slippage = {self.atsa_data['debt_to_gsdp_scenarios']['high_subsidy_slippage'][-1]}% (Breaches 20% FRBM cap), "
            f"Capex Consolidation = {self.atsa_data['debt_to_gsdp_scenarios']['capex_consolidation'][-1]}%"
        )
        return f"{quant_summary}\n\nRETRIEVED OFFICIAL DOCUMENT EXCERPTS:\n{doc_context}"

    def ask_copilot(self, user_query, persona="Citizen"):
        retrieved = self.retrieve(user_query, top_k=4)
        context = self._format_context(retrieved)

        persona_rules = {
            "Citizen": "Explain like I am 15. Use everyday household budget analogies (e.g., scaling ₹7.69 lakh crore down to a ₹76,900/month family budget). Avoid heavy econometric jargon. End with 1 surprising fun fact.",
            "Analyst": "Respond as a senior public finance economist. Cite exact OLS/ARIMAX model parameters (2.15x vs 0.52x multiplier), FRBM thresholds, and exact document/page citations.",
            "Investor": "Focus strictly on SGST/SOTR revenue buoyancy, infrastructure capital outlay execution, DISCOM power subsidy risks, and Maharashtra's 2030 $1 Trillion GSDP trajectory."
        }

        sys_inst = (
            f"You are an unbiased Maharashtra Fiscal Policy Copilot. {persona_rules.get(persona, persona_rules['Citizen'])}\n"
            f"Ground every claim strictly in the provided context. Always include inline citations like (Source: filename, p. X)."
        )

        resp = self.client.models.generate_content(
            model=self.model_name,
            contents=f"Context:\n{context}\n\nQuestion: {user_query}",
            config=types.GenerateContentConfig(
                system_instruction=sys_inst,
                temperature=0.2
            )
        )
        return resp.text, retrieved

    def neutralize_headline(self, headline_or_debate):
        retrieved = self.retrieve(headline_or_debate, top_k=5)
        context = self._format_context(retrieved)

        sys_inst = (
            "You are a strictly neutral public finance fact-checker eliminating left-vs-right political spin. "
            "Analyze the user's headline or debate topic using ONLY the provided context. "
            "Output ONLY valid JSON with exactly these 3 keys:\n"
            "1. 'welfare_argument': The strongest economic/social case supporting the welfare/subsidy side (2-3 crisp sentences).\n"
            "2. 'fiscal_prudence_argument': The strongest economic/debt-sustainability case supporting fiscal restraint/capex (2-3 crisp sentences).\n"
            "3. 'what_the_numbers_say': Objective reality check combining our Phase-2 econometric outputs and exact PDF/page citations."
        )

        resp = self.client.models.generate_content(
            model=self.model_name,
            contents=f"Context:\n{context}\n\nHeadline/Debate: {headline_or_debate}",
            config=types.GenerateContentConfig(
                system_instruction=sys_inst,
                response_mime_type="application/json",
                temperature=0.1
            )
        )
        return json.loads(resp.text), retrieved

    def generate_policy_memo(self, sim_results_dict):
        retrieved = self.retrieve("fiscal deficit FRBM capital outlay subsidy rationalization Maharashtra", top_k=4)
        context = self._format_context(retrieved)

        sys_inst = (
            "Write a crisp, 250-word Executive Policy Memo addressed to the Maharashtra Finance Department summarizing the user's "
            "simulated budget allocation, its 2030 GSDP impact, FRBM 3% deficit compliance, and concrete recommendations backed by citations."
        )

        resp = self.client.models.generate_content(
            model=self.model_name,
            contents=f"Context:\n{context}\n\nSimulated Budget Parameters:\n{json.dumps(sim_results_dict, indent=2)}",
            config=types.GenerateContentConfig(
                system_instruction=sys_inst,
                temperature=0.25
            )
        )
        return resp.text
