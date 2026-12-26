const api = require("../../utils/api")

const EXAMPLES = [
  "人参的性味归经是什么？",
  "黄芪的功能与主治有哪些？",
  "当归的用法用量是怎样的？",
  "麻黄的注意事项是什么？",
]

function plainText(text) {
  return (text || "")
    .replace(/\*\*(.*?)\*\*/g, "$1")
    .replace(/`([^`]+)`/g, "$1")
    .trim()
}

Page({
  data: {
    health: null,
    messages: [],
    input: "",
    loading: false,
    sessionId: "",
    examples: EXAMPLES,
    scrollTo: "",
    recording: false,
    recognizing: false,
  },

  onLoad() {
    this._recorder = wx.getRecorderManager()
    this._recorder.onStop((res) => this._onRecordStop(res))
    this._recordFormat = "wav"
    this._recorder.onError(() => {
      if (this._recordFormat === "wav") {
        this._recordFormat = "mp3"
        this.setData({ recording: true, recognizing: false })
        this._recorder.start({
          duration: 30000,
          sampleRate: 16000,
          numberOfChannels: 1,
          encodeBitRate: 48000,
          format: "mp3",
        })
        return
      }
      this.setData({ recording: false, recognizing: false })
      wx.showToast({ title: "录音失败", icon: "none" })
    })
  },

  onShow() {
    const app = getApp()
    if (!app.requireGuest()) return
    this.setData({ health: app.globalData.health })
    if (!app.globalData.health) {
      app.refreshHealth().then((health) => this.setData({ health }))
    }
    const pending = wx.getStorageSync("pendingQuestion")
    if (pending) {
      wx.removeStorageSync("pendingQuestion")
      this.setData({ input: pending }, () => this.send())
    }
  },

  onInput(e) {
    this.setData({ input: e.detail.value })
  },

  askExample(e) {
    const q = e.currentTarget.dataset.q
    this.setData({ input: q }, () => this.send())
  },

  resetSession() {
    this.setData({
      messages: [],
      sessionId: "",
      input: "",
      scrollTo: "",
    })
  },

  openGraph(e) {
    const name = e.currentTarget.dataset.name
    if (!name) return
    wx.navigateTo({
      url: `/pages/graph/graph?drug=${encodeURIComponent(name)}`,
    })
  },

  toggleSources(e) {
    const id = e.currentTarget.dataset.id
    const messages = this.data.messages.map((m) => {
      if (m.id === id) return { ...m, showSources: !m.showSources }
      return m
    })
    this.setData({ messages })
  },

  onMicStart() {
    if (this.data.loading || this.data.recognizing || this.data.recording) return
    const start = () => {
      this.setData({ recording: true })
      this._recordFormat = this._recordFormat || "wav"
      this._recorder.start({
        duration: 30000,
        sampleRate: 16000,
        numberOfChannels: 1,
        encodeBitRate: 48000,
        format: this._recordFormat,
      })
    }
    wx.getSetting({
      success: (res) => {
        if (res.authSetting["scope.record"]) {
          start()
          return
        }
        wx.authorize({
          scope: "scope.record",
          success: start,
          fail: () => {
            wx.showModal({
              title: "需要麦克风",
              content: "语音提问需要麦克风权限，识别结果会放进输入框，不会自动发送。",
              confirmText: "去设置",
              success: (r) => {
                if (r.confirm) wx.openSetting()
              },
            })
          },
        })
      },
    })
  },

  onMicEnd() {
    if (!this.data.recording) return
    this.setData({ recording: false, recognizing: true })
    this._recorder.stop()
  },

  _onRecordStop(res) {
    const path = res && res.tempFilePath
    if (!path) {
      this.setData({ recognizing: false })
      wx.showToast({ title: "没录到声音", icon: "none" })
      return
    }
    api
      .transcribe(path)
      .then((body) => {
        const text = ((body && body.text) || "").trim()
        if (!text) {
          wx.showToast({ title: "没听清，请再说一次", icon: "none" })
          return
        }
        const prev = (this.data.input || "").trim()
        this.setData({ input: prev ? prev + text : text })
        wx.showToast({ title: "已填入，可修改后发送", icon: "none" })
      })
      .catch((err) => {
        wx.showToast({
          title: (err && err.message) || "识别失败",
          icon: "none",
          duration: 2500,
        })
      })
      .then(() => this.setData({ recognizing: false }))
  },

  send() {
    const question = (this.data.input || "").trim()
    if (!question || this.data.loading) return

    const userMsg = {
      id: "u_" + Date.now(),
      role: "user",
      content: question,
    }
    const messages = this.data.messages.concat(userMsg)
    this.setData({
      messages,
      input: "",
      loading: true,
      scrollTo: "thread-end",
    })

    api
      .chat({ question, sessionId: this.data.sessionId })
      .then((res) => {
        const aiMsg = {
          id: "a_" + Date.now(),
          role: "assistant",
          content: plainText(res.answer),
          sources: res.sources || [],
          issues: res.consistency_issues || [],
          latencyMs: res.latency_ms,
          showSources: false,
          images: [],
          imageDrug: "",
          imageDisclaimer: "",
        }
        this.setData({
          messages: this.data.messages.concat(aiMsg),
          sessionId: res.session_id || this.data.sessionId,
          loading: false,
          scrollTo: "msg-" + aiMsg.id,
        })
        const q = (res.sources && res.sources[0] && res.sources[0].drug_name) || question
        return api.referenceImages(q, 3).then((imgRes) => {
          if (!imgRes || !imgRes.images || !imgRes.images.length) return
          const messages = this.data.messages.map((m) => {
            if (m.id !== aiMsg.id) return m
            return {
              ...m,
              images: imgRes.images,
              imageDrug: imgRes.drug_name || q,
              imageDisclaimer: imgRes.disclaimer || "",
            }
          })
          this.setData({ messages })
        }).catch(() => {})
      })
      .catch((err) => {
        const aiMsg = {
          id: "e_" + Date.now(),
          role: "assistant",
          content: "暂时无法回答：" + (err.message || "请确认后端已启动"),
          sources: [],
          issues: [],
          showSources: false,
        }
        this.setData({
          messages: this.data.messages.concat(aiMsg),
          loading: false,
          scrollTo: "thread-end",
        })
      })
  },
})
