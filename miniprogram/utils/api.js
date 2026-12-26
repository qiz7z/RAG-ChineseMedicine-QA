const { apiBase, timeoutMs } = require("./config")

function getUserId() {
  const app = getApp()
  return (app && app.globalData && app.globalData.userId) || ""
}

function request({ path, method = "GET", data, header = {} }) {
  return new Promise((resolve, reject) => {
    const userId = getUserId()
    wx.request({
      url: `${apiBase}${path}`,
      method,
      data,
      timeout: timeoutMs,
      header: {
        "Content-Type": "application/json",
        ...(userId ? { "X-User-Id": userId } : {}),
        ...header,
      },
      success(res) {
        if (res.statusCode >= 200 && res.statusCode < 300) {
          resolve(res.data)
          return
        }
        const detail =
          (res.data && (res.data.detail || res.data.message)) ||
          `HTTP ${res.statusCode}`
        reject(new Error(typeof detail === "string" ? detail : JSON.stringify(detail)))
      },
      fail(err) {
        reject(new Error(err.errMsg || "网络请求失败"))
      },
    })
  })
}

function health() {
  return request({ path: "/api/v1/health" })
}

function chat({ question, sessionId, returnSources = true }) {
  const data = { question, return_sources: returnSources }
  if (sessionId) data.session_id = sessionId
  return request({ path: "/api/v1/chat", method: "POST", data })
}

function search({ q, drug, section, topK = 8 }) {
  const data = { q, top_k: topK }
  if (drug) data.drug = drug
  if (section) data.section = section
  return request({ path: "/api/v1/search", data })
}

function listDrugs({ keyword, limit = 80 } = {}) {
  const data = { limit }
  if (keyword) data.keyword = keyword
  return request({ path: "/api/v1/drugs", data })
}

function drugGraph(q) {
  const data = {}
  if (q) data.q = q
  return request({ path: "/api/v1/graph", data })
}

function referenceImages(q, limit = 3) {
  return request({ path: "/api/v1/images", data: { q, limit } })
}

function listFacts() {
  return request({ path: "/api/v1/memory/facts" })
}

function deleteFact(factId) {
  return request({ path: `/api/v1/memory/facts/${factId}`, method: "DELETE" })
}

function transcribe(filePath) {
  return new Promise((resolve, reject) => {
    const userId = getUserId()
    wx.uploadFile({
      url: `${apiBase}/api/v1/asr`,
      filePath,
      name: "file",
      timeout: timeoutMs,
      header: userId ? { "X-User-Id": userId } : {},
      success(res) {
        let body = res.data
        try {
          body = typeof body === "string" ? JSON.parse(body) : body
        } catch (e) {
          reject(new Error("识别结果无法解析"))
          return
        }
        if (res.statusCode >= 200 && res.statusCode < 300) {
          resolve(body)
          return
        }
        const detail = (body && (body.detail || body.message)) || `HTTP ${res.statusCode}`
        reject(new Error(typeof detail === "string" ? detail : JSON.stringify(detail)))
      },
      fail(err) {
        reject(new Error(err.errMsg || "上传录音失败"))
      },
    })
  })
}

module.exports = {
  health,
  chat,
  search,
  listDrugs,
  drugGraph,
  referenceImages,
  listFacts,
  deleteFact,
  transcribe,
}
