# বডি মেজারমেন্ট — ওয়েব UI (Vercel + Python সার্ভার দুই জায়গাতেই একই)

এই ফোল্ডারের পেজটাই **একমাত্র UI**:

- **Vercel-এ** (স্ট্যাটিক): সব AI প্রসেসিং ইউজারের ব্রাউজারের ভেতরে হয় (`measure-engine.js`)।
- **`python demo_server.py` দিয়ে**: একই পেজ, কিন্তু ছবি Python সার্ভারে (`app.py`) মাপা হয়।

পেজ নিজেই `/health` দেখে ঠিক করে কোন ইঞ্জিন ব্যবহার করবে। দুই ইঞ্জিন একই `pose_landmarker_heavy` মডেল আর একই MediaPipe ভার্সন (0.10.20) ব্যবহার করে, আর একই হিসাব করে।
তুলনা করতে চাইলে Python সার্ভারে `http://localhost:8001/?engine=browser` খুলুন। তাহলে একই পেজ ব্রাউজার ইঞ্জিনে চলবে।

| ফাইল | কাজ |
|---|---|
| `index.html` | ধাপে ধাপে মোবাইল-ফার্স্ট UI: উচ্চতা → সামনের ছবি → পাশের ছবি → ফলাফল |
| `camera.js` | লাইভ ক্যামেরা: রিয়েল-টাইম পোজ গাইড (পুরো শরীর, দূরত্ব, মাঝখানে, হাত, পাশ ফেরা, ফোন সোজা, স্থির) আর ৩-২-১ অটো ছবি |
| `measure-engine.js` | `app.py`-এর JavaScript পোর্ট। `app.py` বদলালে এটাও একইভাবে বদলাতে হবে। |

## Vercel-এ লাইভ করার নিয়ম (ফ্রি)

1. GitHub রিপোতে পুশ করুন।
2. [vercel.com](https://vercel.com) → **Add New → Project** → রিপো সিলেক্ট করুন।
3. **Root Directory**: `vercel-web`, **Framework Preset**: `Other` → **Deploy**।

লাইভ ক্যামেরার জন্য `https` লাগে। Vercel নিজে থেকেই https দেয়।

## লোকাল টেস্ট
```powershell
python -m http.server 8080 -d vercel-web
```
তারপর `http://localhost:8080/` খুলুন।
