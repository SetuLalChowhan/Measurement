# বডি মেজারমেন্ট — Vercel Browser Version

এই ফোল্ডারটি সম্পূর্ণ **স্ট্যাটিক (সার্ভারহীন)** ভার্সন। সব AI প্রসেসিং (`@mediapipe/tasks-vision` `pose_landmarker_heavy`) সরাসরি ইউজারের ব্রাউজারের ভেতরেই হয়।

## Vercel-এ লাইভ করার নিয়ম (১০০% ফ্রি)

1. আপনার GitHub রিপোজিটরিতে `vercel-web/` ফোল্ডারটি পুশ করুন।
2. [vercel.com](https://vercel.com)-এ লগইন করে **Add New → Project** ক্লিক করুন।
3. আপনার GitHub রিপো সিলেক্ট করে **Root Directory** হিসেবে **`vercel-web`** বেছে নিন।
4. **Framework Preset:** `Other` রেখে **Deploy** চাপুন।

৩০ সেকেন্ডেই আপনার পার্মানেন্ট ফ্রি `https://your-project.vercel.app` লিংক রেডি হয়ে যাবে!

## লোকাল টেস্ট
ES module (`type="module"`) ব্যবহার করায় ফাইলটি সরাসরি ডাবল-ক্লিক না করে যেকোনো স্ট্যাটিক সার্ভার দিয়ে খুলুন:
```powershell
python -m http.server 8080 -d vercel-web
```
তারপর ব্রাউজারে `http://localhost:8080/` খুলুন।
