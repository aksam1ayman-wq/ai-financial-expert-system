"""
Expert-system component of the AI Financial Decision Support Expert System.

IF-THEN rules evaluate business financial health and produce a risk level,
an explanation (why), and recommendations. This module is pure Python and has
no web or GUI dependencies, so it can be unit-tested on its own.
"""


class FinancialExpertSystem:
    """Rule-based expert system that explains business financial risks."""

    RULES_DESCRIPTION = [
        ("R1", "نسبة المصروفات التشغيلية إلى المبيعات",
         "إذا كانت النسبة >= 75% فخطر مرتفع (3 نقاط)، وإذا >= 60% فخطر متوسط (نقطتان)، وإلا فالوضع مقبول."),
        ("R2", "الاحتياطي النقدي مقابل المصروفات",
         "إذا كان النقد أقل من 25% من المصروفات (3 نقاط)، أو أقل من 75% (نقطتان)، وإلا فالاحتياطي كافٍ."),
        ("R3", "اتجاه نمو المبيعات",
         "إذا كان النمو <= -15% (3 نقاط)، أو سالبًا (نقطة)، وإلا فالنمو غير سالب."),
        ("R4", "نسبة المرتجعات",
         "إذا كانت >= 12% (نقطتان)، أو >= 7% (نقطة)، وإلا فلا تشكل خطرًا."),
        ("R5", "نسبة الإنفاق التسويقي إلى المبيعات",
         "إذا تجاوزت 15% تُضاف نقطة خطر."),
        ("R6", "قيمة المخزون مقابل المبيعات",
         "إذا تجاوز المخزون 80% من المبيعات الشهرية تُضاف نقطة خطر."),
        ("R7", "هامش الربح المتوقع",
         "إذا كان سالبًا (3 نقاط)، أو أقل من 10% (نقطتان)، وإلا فهو إيجابي وصحي."),
    ]

    @staticmethod
    def analyze(data, predicted_sales, predicted_profit):
        sales = data["monthly_sales"]
        expenses = data["operating_expenses"]
        marketing = data["marketing_spend"]
        cash = data["cash_balance"]
        inventory = data["inventory_value"]
        returns_rate = data["returns_rate_pct"]
        growth = data["sales_growth_pct"]

        expense_ratio = expenses / max(sales, 1)
        marketing_ratio = marketing / max(sales, 1)
        predicted_margin = predicted_profit / max(predicted_sales, 1)

        findings = []
        recommendations = []
        triggered = []
        risk_points = 0

        # Rule 1: Operating expense ratio
        if expense_ratio >= 0.75:
            findings.append("المصروفات التشغيلية مرتفعة جدًا مقارنة بالمبيعات.")
            recommendations.append("راجع التكاليف الثابتة والمتغيرة وحدد مصروفات يمكن تخفيضها.")
            risk_points += 3
            triggered.append("R1-high")
        elif expense_ratio >= 0.60:
            findings.append("المصروفات التشغيلية مرتفعة نسبيًا.")
            recommendations.append("أعد ميزانية شهرية للمصروفات وراقب تجاوز الإنفاق.")
            risk_points += 2
            triggered.append("R1-mid")
        else:
            findings.append("نسبة المصروفات التشغيلية داخل النطاق المقبول في قواعد المشروع.")

        # Rule 2: Cash reserve
        if cash < expenses * 0.25:
            findings.append("الرصيد النقدي منخفض مقارنة بالمصروفات التشغيلية.")
            recommendations.append("حسّن تحصيل النقد وتجنب الإنفاق غير الضروري.")
            risk_points += 3
            triggered.append("R2-high")
        elif cash < expenses * 0.75:
            findings.append("الاحتياطي النقدي قد لا يكفي لمصروفات شهر كامل.")
            recommendations.append("ابنِ احتياطيًا نقديًا أكبر وراقب التدفق النقدي أسبوعيًا.")
            risk_points += 2
            triggered.append("R2-mid")
        else:
            findings.append("الاحتياطي النقدي يبدو كافيًا وفق القاعدة المبسطة المستخدمة.")

        # Rule 3: Sales trend
        if growth <= -15:
            findings.append("المبيعات في انخفاض كبير.")
            recommendations.append("حقق في سبب انخفاض المبيعات وجرب عروضًا ترويجية مستهدفة.")
            risk_points += 3
            triggered.append("R3-high")
        elif growth < 0:
            findings.append("نمو المبيعات سالب.")
            recommendations.append("راجع آراء العملاء والتسعير وأداء التسويق.")
            risk_points += 1
            triggered.append("R3-mid")
        else:
            findings.append("نمو المبيعات غير سالب.")

        # Rule 4: Returns
        if returns_rate >= 12:
            findings.append("نسبة مرتجعات المنتجات مرتفعة.")
            recommendations.append("راجع جودة المنتج والوصف والتوصيل ودعم العملاء.")
            risk_points += 2
            triggered.append("R4-high")
        elif returns_rate >= 7:
            findings.append("نسبة المرتجعات تحتاج إلى انتباه.")
            recommendations.append("تتبع أكثر المنتجات إرجاعًا وحقق في الأسباب المشتركة.")
            risk_points += 1
            triggered.append("R4-mid")

        # Rule 5: Marketing spend
        if marketing_ratio > 0.15:
            findings.append("الإنفاق التسويقي مرتفع مقارنة بالمبيعات الحالية.")
            recommendations.append("قِس معدل تحويل الحملات وأوقف الحملات ضعيفة الأداء.")
            risk_points += 1
            triggered.append("R5")

        # Rule 6: Inventory
        if inventory > sales * 0.80:
            findings.append("قيمة المخزون مرتفعة مقارنة بالمبيعات الشهرية.")
            recommendations.append("راجع المخزون بطيء الحركة وتجنب إعادة الطلب غير الضرورية.")
            risk_points += 1
            triggered.append("R6")

        # Rule 7: Predicted profit margin
        if predicted_margin < 0:
            findings.append("النموذج يتوقع خسارة في الشهر القادم.")
            recommendations.append("أعد فحص التسعير والتكاليف قبل زيادة الإنفاق أو المخزون.")
            risk_points += 3
            triggered.append("R7-high")
        elif predicted_margin < 0.10:
            findings.append("هامش الربح المتوقع منخفض.")
            recommendations.append("ابحث عن تخفيضات عملية في التكاليف وراجع هوامش المنتجات.")
            risk_points += 2
            triggered.append("R7-mid")
        else:
            findings.append("هامش الربح المتوقع موجب وأعلى من حد المشروع (10%).")

        if risk_points >= 8:
            risk_level = "HIGH"
        elif risk_points >= 4:
            risk_level = "MEDIUM"
        else:
            risk_level = "LOW"

        if not recommendations:
            recommendations.append("استمر في متابعة المبيعات والمصروفات والتدفق النقدي ومرتجعات العملاء.")

        return {
            "risk_level": risk_level,
            "risk_points": risk_points,
            "expense_ratio": expense_ratio,
            "marketing_ratio": marketing_ratio,
            "predicted_margin": predicted_margin,
            "findings": findings,
            "recommendations": recommendations,
            "triggered_rules": triggered,
        }
