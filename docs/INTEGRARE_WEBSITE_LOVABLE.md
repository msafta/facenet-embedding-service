# Integrare Website AsphaltOS → Serviciu Embedding (MobileFaceNet)

Document pentru echipa Lovable (website / HR) + **Supabase Edge Functions**.  
Serviciul de embedding generează vectorul facial la salvarea / actualizarea pozei de înscriere a angajatului. **Nu** face recunoaștere și **nu** decide identitatea — doar `imagine → vector`.

Recunoașterea rămâne pe telefon (Pontaj). Website-ul + API-ul principal stochează vectorul și îl trimit pe mobil prin `bootstrap` / `sync`.

**Serviciu live (producție):**

```text
https://embeddings.asphalt-os.com
```

Health (fără auth): `GET https://embeddings.asphalt-os.com/health` → verificat OK (`embeddingDim: 192`, `modelVersion: 1`).

---

## 1. Setări necesare (Supabase / Lovable)

Configurează aceste **secrets** (Supabase Edge Function secrets / env), **nu** în codul client (browser):

| Setare | Valoare producție | Descriere |
|--------|-------------------|-----------|
| `EMBEDDING_SERVICE_URL` | `https://embeddings.asphalt-os.com` | URL de bază (**fără** slash final) |
| `EMBEDDING_SERVICE_TOKEN` | același secret ca pe server | Shared secret; pe server se numește `EMBEDDING_AUTH_TOKEN` |

**Important:**

- Apelurile se fac **doar din Supabase Edge Functions** (sau alt backend), **niciodată** din browser — altfel tokenul e expus.
- Autentificare: header `Authorization: Bearer <EMBEDDING_SERVICE_TOKEN>` (sau `X-Embedding-Token`).
- Nu se folosește allowlist pe IP: egress-ul Supabase nu e stabil. Securitatea = **HTTPS + Bearer token**.
- Timeout recomandat în Edge Function: **10–30 s** (enrollment pe CPU; tipic sub ~500 ms–câteva secunde).
- `/health` este public (OK pentru monitoring). `/v1/embeddings` **necesită** token.

Mapare către modelul mobil (`FaceEmbeddingDto`):

| Câmp DB / API mobil | Sursă din răspunsul serviciului |
|---------------------|----------------------------------|
| `employeeId` | ID-ul angajatului din HR (trimis și ca `employeeId` în request) |
| `version` | `data.modelVersion` |
| `vector` | `data.vector` (192 float-uri, deja L2-normalizate) |

`recognitionThreshold` pe mobil **nu** vine din acest serviciu. Pentru MobileFaceNet începeți din date reale (~**0.22–0.28**), **nu** 0.85.

---

## 2. Apeluri către serviciu

### 2.1. Health check (opțional, fără auth)

```http
GET https://embeddings.asphalt-os.com/health
```

### 2.2. Generare embedding (obligatoriu la salvare poză)

Apelat din Edge Function când se creează sau se înlocuiește poza de enrollment.

```http
POST https://embeddings.asphalt-os.com/v1/embeddings
Authorization: Bearer {EMBEDDING_SERVICE_TOKEN}
Content-Type: multipart/form-data
```

Alternativ la Bearer:

```http
X-Embedding-Token: {EMBEDDING_SERVICE_TOKEN}
```

#### Câmpuri `multipart/form-data`

| Câmp | Tip | Obligatoriu | Note |
|------|-----|-------------|------|
| `image` | fișier | da | JPEG sau PNG — poza de înscriere |
| `employeeId` | string | nu | Echo în răspuns; util pentru log / upsert |
| `detectFace` | bool | nu (default `true`) | `true` = detectează o singură față și crop; `false` = imaginea e deja crop de față |

**Recomandare v1:** `detectFace=true` (poză frontală clară, o singură persoană).

#### Exemplu `curl`

```bash
curl -sS -X POST "https://embeddings.asphalt-os.com/v1/embeddings" \
  -H "Authorization: Bearer $EMBEDDING_SERVICE_TOKEN" \
  -F "image=@./poza-angajat.jpg" \
  -F "employeeId=uuid-angajat" \
  -F "detectFace=true"
```

#### Notă pentru Supabase Edge Functions (Deno)

Construiește `FormData` / `multipart` și apelează cu `fetch`. Exemplu orientativ:

```ts
const form = new FormData();
form.append(
  "image",
  new Blob([imageBytes], { type: "image/jpeg" }),
  "enroll.jpg",
);
form.append("employeeId", employeeId);
form.append("detectFace", "true");

const res = await fetch(`${EMBEDDING_SERVICE_URL}/v1/embeddings`, {
  method: "POST",
  headers: {
    Authorization: `Bearer ${EMBEDDING_SERVICE_TOKEN}`,
    // Nu seta manual Content-Type — fetch pune boundary-ul pentru multipart
  },
  body: form,
});

const body = await res.json();
if (!res.ok || body.success !== true) {
  // mapează body.code → UX (NO_FACE, MULTIPLE_FACES, …)
  throw new Error(body.code ?? `HTTP_${res.status}`);
}
// body.data.vector, body.data.modelVersion, …
```

#### Flux recomandat pe website

1. Utilizatorul încarcă / înlocuiește poza angajatului (UI Lovable).
2. Edge Function (sau backend) apelează `POST /v1/embeddings`.
3. **Succes:** salvează poza în storage (ex. Supabase Storage) + upsert embedding (`employeeId`, `version`, `vector`).
4. **Eroare față** (`NO_FACE`, `MULTIPLE_FACES`, `FACE_TOO_SMALL`): blochează „enrollment complet” sau marchează „înscriere incompletă” + mesaj clar în UI.
5. **Eroare tehnică** (`UNAUTHORIZED`, `MODEL_UNAVAILABLE`, timeout): „serviciu indisponibil”, retry / support — **nu** șterge embedding-ul vechi dacă exista deja unul valid.

La schimbarea modelului pe server (`modelVersion` incrementat): job de re-înscriere în batch pentru toți angajații cu poză.

---

## 3. Răspunsuri de la serviciu

### 3.1. `GET /health` — 200

```json
{
  "ok": true,
  "modelVersion": 1,
  "modelSha256": "8005cc62938e041dc2dc2e766e594ca3ce844fca4f4907bc996ad9177015a143",
  "embeddingDim": 192
}
```

| Câmp | Semnificație |
|------|----------------|
| `ok` | `true` dacă modelul TFLite e încărcat |
| `modelVersion` | Versiunea logică (se incrementează la schimbarea modelului) |
| `modelSha256` | Hash-ul `mobilefacenet.tflite` |
| `embeddingDim` | **192** |

Dacă `ok` este `false`, nu apela enrollment până la remediere.

---

### 3.2. `POST /v1/embeddings` — succes 200

```json
{
  "success": true,
  "data": {
    "employeeId": "uuid-angajat",
    "modelVersion": 1,
    "embeddingDim": 192,
    "vector": [0.012, -0.034, "... 192 float-uri ..."],
    "face": {
      "boundingBox": { "x": 120, "y": 80, "width": 200, "height": 240 },
      "detector": "mediapipe"
    }
  }
}
```

| Câmp | Semnificație |
|------|----------------|
| `success` | `true` |
| `data.employeeId` | Echo din request (sau `null`) |
| `data.modelVersion` | De salvat ca `version` în DB / sync mobil |
| `data.embeddingDim` | Trebuie să fie `192` |
| `data.vector` | 192 float, **L2-normalizate** — gata de trimis pe telefon |
| `data.face` | Prezent dacă `detectFace=true`; `null` dacă `false` |
| `data.face.boundingBox` | Crop (după marginea de 25%), pixeli pe imaginea cu EXIF aplicat |
| `data.face.detector` | Momentan `"mediapipe"` |

**Nu** logați vectorul complet sau imaginea brută în logurile de producție.

---

### 3.3. Erori

Corp tipic:

```json
{
  "success": false,
  "code": "NO_FACE",
  "message": "No face detected",
  "detail": null
}
```

| HTTP | `code` | Când | Acțiune UI sugerată |
|------|--------|------|---------------------|
| 400 | `NO_FACE` | Nicio față detectată | Cere o poză frontală clară, o singură persoană |
| 400 | `MULTIPLE_FACES` | Mai multe fețe | Cere o poză doar cu angajatul |
| 400 | `INVALID_IMAGE` | Fișier corupt / format nesuportat | Reîncarcă JPEG/PNG valid |
| 401 | `UNAUTHORIZED` | Token lipsă sau greșit | Config / secrets — nu e greșeala userului |
| 422 | `FACE_TOO_SMALL` | Fața e prea mică în cadru | Cere o poză mai apropiată |
| 503 | `MODEL_UNAVAILABLE` | Modelul TFLite nu e încărcat | Retry / alertă ops |

Mesajele din `message` sunt în engleză; mapează `code` la texte românești în UI.

---

## 4. Checklist scurt pentru Lovable / Supabase

- [ ] Secrets: `EMBEDDING_SERVICE_URL=https://embeddings.asphalt-os.com` + `EMBEDDING_SERVICE_TOKEN` (doar Edge Function / server)
- [ ] Apel **doar** din Edge Function, nu din browser
- [ ] La create/update poză angajat → `POST /v1/embeddings` cu `detectFace=true` (multipart)
- [ ] La succes → upsert `employeeId` + `version` (`modelVersion`) + `vector`
- [ ] La `NO_FACE` / `MULTIPLE_FACES` / `FACE_TOO_SMALL` → UX clar, fără embedding invalid
- [ ] Bootstrap/sync mobil servește embeddings pentru angajații înscriși
- [ ] Nu expune tokenul în frontend; nu loga imaginile / vectorii compleți
- [ ] Timeout Edge Function suficient (10–30 s)

---

## 5. Referințe

- Contract detaliat: `PLAN.md` din repo-ul `AsphaltOS-face-embedding-service`
- Deploy Hetzner / CloudPanel: `deploy/DEPLOY_HETZNER.md`
- Preprocesare / crop: `PREPROCESS.md`
- Parity Android (cosine ~0.987 pe fixture real): `VERIFY.md`
- OpenAPI: `https://embeddings.asphalt-os.com/docs` (același host; nu e nevoie pentru producție)
