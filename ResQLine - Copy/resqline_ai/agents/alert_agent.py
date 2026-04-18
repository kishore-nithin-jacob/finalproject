import winsound
import time


class AlertAgent:

    def trigger(self, risk):

        if risk == "HIGH RISK":
            print("\n⚠️ WARNING: High Risk Detected")
            winsound.Beep(1000, 300)

        elif risk == "CRITICAL RISK":
            print("\n🚨🚨 CRITICAL ALERT 🚨🚨")

            for _ in range(3):
                winsound.Beep(1500, 500)
                time.sleep(0.2)