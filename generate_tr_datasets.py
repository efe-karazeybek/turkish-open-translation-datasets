import os
import json
import time
from collections import Counter
from datetime import datetime, timezone
from google import genai
from pydantic import BaseModel

client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

class TranslationPair(BaseModel):
    source_text: str      # Kaynak dildeki doğal cümle
    turkish_text: str     # Doğal, akıcı ve deyimsel Türkçe karşılığı
    domain: str           # teknoloji, günlük konuşma, hukuk/resmi, sağlık, eğitim, finans
    register: str         # resmi / günlük / teknik
    quality_verified: bool

class BatchPairs(BaseModel):
    items: list[TranslationPair]

LANGUAGES = {
    "en": ("İngilizce", "English"),
    "de": ("Almanca", "German"),
    "es": ("İspanyolca", "Spanish"),
    "fr": ("Fransızca", "French"),
    "pt": ("Portekizce", "Portuguese"),
    "ar": ("Modern Standart Arapça", "Modern Standard Arabic"),
}

models_to_try = [
    "gemini-3.5-flash-lite",
    "gemini-3-flash-preview",
    "gemini-2.5-flash-lite",
]

os.makedirs("datasets", exist_ok=True)
os.makedirs("instruct_datasets", exist_ok=True)
now_utc = datetime.now(timezone.utc)
month_tag = now_utc.strftime("%Y_%m")

stats_summary = {}
total_new_all = 0

for lang_code, (lang_tr_name, lang_en_name) in LANGUAGES.items():
    pair_file = f"datasets/{lang_code}_tr_{month_tag}.jsonl"
    instruct_file = f"instruct_datasets/{lang_code}_tr_instruct_{month_tag}.jsonl"

    existing_tr = set()
    domain_counts = Counter()

    # Mevcut kayıtları oku (tekrar üretimini engelle)
    for fname in os.listdir("datasets"):
        if fname.startswith(f"{lang_code}_tr_") and fname.endswith(".jsonl"):
            with open(os.path.join("datasets", fname), "r", encoding="utf-8") as f:
                for line in f:
                    try:
                        obj = json.loads(line)
                        existing_tr.add(obj["turkish_text"].strip().lower())
                        domain_counts[obj.get("domain", "genel")] += 1
                    except Exception:
                        pass

    prompt = f"""
    Açık kaynak Türkçe yapay zeka eğitim ve makine çevirisi veri seti için
    25 adet tamamen özgün, doğal ve yüksek kaliteli {lang_tr_name} ({lang_en_name}) - Türkçe cümle çifti üret.

    KURALLAR:
    1. Konu çeşitliliği sağla: yazılım/teknoloji, günlük konuşma, resmi/idari yazışma, sağlık, eğitim, seyahat ve ekonomi.
    2. Çeviriler asla kelime kelime (robotik) olmasın; {lang_tr_name} dilindeki bir deyim veya kalıp, Türkçede en doğal karşılığıyla ifade edilsin.
    3. Türkçe yazım ve noktalama kurallarına (TDK) %100 uy.
    4. Her çifti kendi içinde denetle; anlam kayması veya bozukluk yoksa quality_verified=true yap.
    """

    response = None
    for attempt in range(4):
        model_name = models_to_try[(attempt + len(lang_code)) % len(models_to_try)]
        try:
            print(f"[{lang_code.upper()} -> TR] Deneme {attempt + 1} ({model_name})")
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config={
                    "response_mime_type": "application/json",
                    "response_schema": BatchPairs,
                    "temperature": 0.9,
                },
            )
            break
        except Exception as e:
            print(f"Geçici yoğunluk ({lang_code} - {model_name}): {e}")
            time.sleep(6)

    added_this_lang = 0
    if response is not None:
        try:
            data = json.loads(response.text)
            with open(pair_file, "a", encoding="utf-8") as pf, open(instruct_file, "a", encoding="utf-8") as inf:
                for item in data.get("items", []):
                    src = item["source_text"].strip()
                    tr = item["turkish_text"].strip()
                    if item.get("quality_verified") and src and tr and tr.lower() not in existing_tr:
                        record = {
                            "source_lang": lang_code,
                            "target_lang": "tr",
                            "source_text": src,
                            "turkish_text": tr,
                            "domain": item.get("domain", "genel"),
                            "register": item.get("register", "günlük"),
                            "timestamp": datetime.now(timezone.utc).isoformat()
                        }
                        pf.write(json.dumps(record, ensure_ascii=False) + "\n")

                        # Çift yönlü LLM Fine-Tuning (Eğitim) formatı
                        inf.write(json.dumps({
                            "instruction": f"Aşağıdaki {lang_tr_name} metni doğal ve akıcı Türkçeye çevir.",
                            "input": src,
                            "output": tr
                        }, ensure_ascii=False) + "\n")

                        inf.write(json.dumps({
                            "instruction": f"Aşağıdaki Türkçe metni doğal {lang_tr_name} diline çevir.",
                            "input": tr,
                            "output": src
                        }, ensure_ascii=False) + "\n")

                        existing_tr.add(tr.lower())
                        domain_counts[item.get("domain", "genel")] += 1
                        added_this_lang += 1
                        total_new_all += 1
        except Exception as e:
            print(f"JSON hatası ({lang_code}): {e}")

    stats_summary[lang_code] = {
        "name": lang_tr_name,
        "total": len(existing_tr),
        "added": added_this_lang
    }
    time.sleep(3)

# Canlı İstatistik Panosu (STATS.md)
grand_total = sum(v["total"] for v in stats_summary.values())
lines = [
    "# Türkçe Açık Kaynak Çeviri & NLP Veri Fabrikası - Canlı İstatistikler",
    "",
    f"- **Son Güncelleme (UTC):** `{now_utc.strftime('%Y-%m-%d %H:%M:%S')}`",
    f"- **Toplam Doğrulanmış Çeviri Çifti:** `{grand_total:,}`",
    f"- **Toplam Çift Yönlü LLM Eğitim Komutu:** `{grand_total * 2:,}`",
    f"- **Son Döngüde Eklenen:** `+{total_new_all}`",
    "",
    "## Dil Çifti Bazında Durum",
    "| Kod | Dil Çifti | Toplam Benzersiz Çift | Son Eklenen | Dosya Yolu |",
    "| :---: | :--- | :---: | :---: | :--- |",
]

for code, info in stats_summary.items():
    lines.append(
        f"| `{code}-tr` | {info['name']} ↔ Türkçe | **{info['total']:,}** | +{info['added']} | `datasets/{code}_tr_{month_tag}.jsonl` |"
    )

with open("STATS.md", "w", encoding="utf-8") as sf:
    sf.write("\n".join(lines) + "\n")

print(f"Döngü tamamlandı: +{total_new_all} yeni çift eklendi. Genel toplam: {grand_total}")
