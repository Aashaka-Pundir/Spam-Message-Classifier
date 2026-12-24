import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import App from './App.jsx'

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
})

function mockApi({ unavailable = false, metrics = null } = {}) {
  vi.stubGlobal('fetch', vi.fn(async (url) => {
    if (unavailable) throw new Error('offline')
    const path = new URL(url).pathname
    const data = {
      '/health': { status: 'ok', model_loaded: false, message_storage: false },
      '/analytics': { total: 0, spam: 0, ham: 0, average_confidence: 0, risk_distribution: {} },
      '/history': [],
    }
    if (path === '/model-metrics') {
      return metrics
        ? { ok: true, status: 200, json: async () => metrics }
        : { ok: false, status: 404, json: async () => ({ error: 'Train first' }) }
    }
    return { ok: true, status: 200, json: async () => data[path] }
  }))
}

describe('dashboard shell', () => {
  it('loads the overview and navigates to the classifier', async () => {
    mockApi()
    render(<App />)
    expect(await screen.findByText('Model setup needed')).not.toBeNull()
    fireEvent.click(screen.getByRole('button', { name: /Message classifier/i }))
    expect(screen.getByRole('heading', { name: 'Message classifier' })).not.toBeNull()
    expect(screen.getByRole('textbox', { name: 'Message to analyze' })).not.toBeNull()
  })

  it('shows an API connection error when the service is unreachable', async () => {
    mockApi({ unavailable: true })
    render(<App />)
    await waitFor(() => expect(screen.getByText(/Could not reach the analysis API/)).not.toBeNull())
  })

  it('renders CV comparison and the selected model holdout report', async () => {
    mockApi({ metrics: {
      dataset: 'Test fixture', rows: 20, selected_model: 'Logistic Regression',
      holdout: { accuracy: 0.9, precision_spam: 0.8, recall_spam: 0.7, f1_spam: 0.75, roc_auc: 0.95, confusion_matrix: [[10, 0], [1, 1]] },
      models: { 'Logistic Regression': { cross_validation: { accuracy: 0.88, spam_precision: 0.8, spam_recall: 0.75, spam_f1: 0.77, roc_auc: 0.92 } } },
    } })
    render(<App />)
    fireEvent.click(screen.getByRole('button', { name: /Model performance/i }))
    expect(await screen.findByText('Selected model · holdout')).not.toBeNull()
    expect(screen.getByText('Logistic Regression ★')).not.toBeNull()
    expect(screen.getByText('Missed Spam')).not.toBeNull()
  })
})
import { useState } from 'react'
import { Check, Link2, LoaderCircle, LockKeyhole, ShieldCheck, Sparkles, ThumbsDown, ThumbsUp, TriangleAlert } from 'lucide-react'
import { api } from '../api.js'
import { formatPercent } from '../utils.js'
import { EmptyState, Heading, HighlightedMessage } from '../components/Shared.jsx'

export function Classifier({ onComplete }) {
  const [message, setMessage] = useState('')
  const [result, setResult] = useState(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [feedback, setFeedback] = useState('')

  const runAnalysis = async (event) => {
    event.preventDefault()
    setError('')
    setResult(null)
    setFeedback('')
    if (!message.trim()) return setError('Paste a message first.')

    setBusy(true)
    try {
      setResult(await api.analyze(message.trim()))
      onComplete()
    } catch (err) {
      setError(err.message)
    } finally {
      setBusy(false)
    }
  }

  const sendFeedback = async (value) => {
    if (!result?.id) return
    try {
      await api.feedback(result.id, value)
      setFeedback(value)
    } catch (err) {
      setError(err.message)
    }
  }

  return (
    <>
      <Heading eyebrow="Real-time inspection" title="Message classifier" description="Analyze text locally through the trained model API. Suspicious URLs are inspected, never visited." />
      <div className="classifier-grid">
        <section className="card panel">
          <div className="panel-head"><div><h2 className="panel-title">Message input</h2><p className="panel-subtitle">Paste an SMS, email, or short message to assess its signals.</p></div><span className="status-pill"><LockKeyhole size={11} />Private by default</span></div>
          <form onSubmit={runAnalysis}>
            <textarea className="textarea" maxLength={5000} value={message} onChange={(event) => setMessage(event.target.value)} placeholder="Paste the message you want to check…" aria-label="Message to analyze" />
            <div className="form-row">
              <span>{message.length.toLocaleString()} / 5,000 characters · Content is not saved by default</span>
              <button className="primary-btn" type="submit" disabled={busy || !message.trim()}>{busy ? <><LoaderCircle size={14} className="spin" /> Analyzing</> : <><Sparkles size={14} /> Analyze message</>}</button>
            </div>
          </form>
          {error && <div className="error-box">{error}</div>}
          <div className="info-banner" style={{ marginTop: 17, marginBottom: 0 }}><b>Safety note:</b> the risk score is an indicator, not a verdict. Confirm unexpected requests directly with the organization.</div>
        </section>

        <section className="card panel result-card">
          <div className="panel-head"><div><h2 className="panel-title">Analysis result</h2><p className="panel-subtitle">Model prediction, risk signals, and next steps</p></div>{result && <span className="status-pill"><Check size={11} color="#57e0c3" />Complete</span>}</div>
          {!result ? <EmptyState icon={ShieldCheck} title="Ready when you are" detail="Submit a message to see its prediction and explanation." /> : (
            <>
              <div className="result-main">
                <div><div className="result-label" style={{ color: result.label === 'Spam' ? '#ff8794' : '#57e0c3' }}>{result.label}</div><div className="result-score">{result.category}{result.category_experimental ? ' · experimental label' : ''}</div></div>
                <span className={`label-pill ${result.risk_level === 'High Risk' ? 'pill-spam' : result.risk_level === 'Medium Risk' ? 'pill-risk' : 'pill-ham'}`}>{result.risk_level}</span>
              </div>
              <div className="risk-meter"><div className="risk-fill" style={{ width: `${result.risk_score}%` }} /></div>
              <div className="risk-caption"><span>Risk score&nbsp; <b>{result.risk_score}/100</b></span><span>Model confidence&nbsp; <b>{formatPercent(result.confidence)}</b></span></div>

              <div className="section-title">Why this result</div>
              <div className="explanation-box">{result.explanation}<br /><span style={{ color: '#7489a4' }}>Confidence is model certainty; risk combines spam probability with pattern checks.</span></div>

              {result.highlighted_spans?.length > 0 && <><div className="section-title">Matched text in your message</div><HighlightedMessage message={message.trim()} spans={result.highlighted_spans} /></>}

              {result.indicators?.length > 0 && <><div className="section-title">Signals detected</div>{result.indicators.slice(0, 6).map((signal, index) => <div className="indicator" key={`${signal.value}-${index}`}><TriangleAlert size={12} /><span><b>{signal.value}</b> — {signal.reason}</span></div>)}</>}

              {result.urls?.length > 0 && <><div className="section-title">Links found · not opened</div>{result.urls.map((url) => <div className="indicator" key={url.url}><Link2 size={12} color={url.suspicious ? '#ff8291' : '#57e0c3'} /><span>{url.host || url.url}{url.suspicious ? ' · needs caution' : ' · no obvious URL rule triggered'}</span></div>)}</>}

              {result.influential_features?.length > 0 && <><div className="section-title">Influential model features</div>{result.influential_features.slice(0, 5).map((item) => <div className="feature-row" key={item.term}><span>{item.term}</span><b className={item.contribution > 0 ? 'positive' : 'negative'}>{item.contribution > 0 ? '+' : ''}{item.contribution}</b></div>)}</>}

              {result.safety_action && <><div className="section-title">Recommended action</div><div className="explanation-box">{result.safety_action}</div></>}

              {result.id && <><div className="section-title">Was this prediction useful?</div><div className="feedback-row"><button className="feedback-btn" onClick={() => sendFeedback('correct')}><ThumbsUp size={11} /> Correct</button><button className="feedback-btn" onClick={() => sendFeedback('incorrect')}><ThumbsDown size={11} /> Incorrect</button><button className="feedback-btn" onClick={() => sendFeedback('not_sure')}>Not sure</button>{feedback && <span style={{ color: '#57e0c3', fontSize: 9, alignSelf: 'center' }}>Feedback recorded.</span>}</div></>}
            </>
          )}
        </section>
      </div>
    </>
  )
}
import { useState } from 'react'
import { AppLayout } from './components/AppLayout.jsx'
import { useDashboardData } from './hooks/useDashboardData.js'
import { Dashboard } from './pages/Dashboard.jsx'
import { Classifier } from './pages/Classifier.jsx'
import { HistoryPage } from './pages/HistoryPage.jsx'
import { Performance } from './pages/Performance.jsx'
import { Explainable, About } from './pages/InfoPages.jsx'

function App() {
  const [page, setPage] = useState('dashboard')
  const [mobileOpen, setMobileOpen] = useState(false)
  const dashboard = useDashboardData()

  const navigate = (nextPage) => {
    setPage(nextPage)
    setMobileOpen(false)
  }

  const pages = {
    dashboard: <Dashboard
      analytics={dashboard.analytics}
      recent={dashboard.recent}
      series={dashboard.predictionSeries}
      navigate={navigate}
      health={dashboard.health}
    />,
    classifier: <Classifier onComplete={dashboard.refresh} />,
    history: <HistoryPage
      history={dashboard.history}
      refreshing={dashboard.refreshing}
      onRefresh={dashboard.refresh}
    />,
    performance: <Performance metrics={dashboard.metrics} />,
    explainable: <Explainable />,
    about: <About />,
  }

  return (
    <AppLayout
      page={page}
      navigate={navigate}
      mobileOpen={mobileOpen}
      setMobileOpen={setMobileOpen}
      health={dashboard.health}
      refreshing={dashboard.refreshing}
      refresh={dashboard.refresh}
      loadError={dashboard.loadError}
    >
      {pages[page]}
    </AppLayout>
  )
}

export default App

