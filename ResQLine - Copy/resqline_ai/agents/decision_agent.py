class DecisionAgent:

    def decide(self, fusion_score):

        if fusion_score >= 1.2:
            return "HIGH RISK"

        elif fusion_score >= 0.6:
            return "MEDIUM RISK"

        else:
            return "LOW RISK"
