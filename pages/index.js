import { useState } from 'react';

const SAMPLE_QUESTIONS = [
  'Find an article that reframes marketing as a conversation with readers, aimed at writers who find self-promotion uncomfortable. Provide the title and author.',
  'List exactly 3 articles about education. Return only the titles.',
  'Find an article that argues past pandemics (such as the bubonic plague) can spur innovation and recovery, and summarise its central argument.',
  'I want practical, beginner-friendly advice on building habits that actually stick. Which article would you recommend, and why?',
];

export default function Home() {
  const [question, setQuestion] = useState('');
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  async function ask() {
    if (!question.trim()) return;
    setLoading(true);
    setResult(null);
    setError(null);
    try {
      const res = await fetch('/api/prompt', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ question }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Request failed');
      setResult(data);
    } catch (e) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  }

  return (
    <div style={{ fontFamily: 'sans-serif', maxWidth: 800, margin: '40px auto', padding: '0 20px' }}>
      <h1 style={{ fontSize: 22, marginBottom: 4 }}>Medium RAG Assistant — Test Console</h1>
      <p style={{ color: '#666', marginBottom: 24, fontSize: 14 }}>
        Type any question and see what the RAG pipeline retrieves and answers.
      </p>

      <div style={{ marginBottom: 16 }}>
        <p style={{ fontSize: 13, color: '#888', marginBottom: 8 }}>Sample questions:</p>
        {SAMPLE_QUESTIONS.map((q, i) => (
          <button
            key={i}
            onClick={() => setQuestion(q)}
            style={{
              display: 'block', textAlign: 'left', background: '#f5f5f5',
              border: '1px solid #ddd', borderRadius: 6, padding: '6px 10px',
              marginBottom: 6, cursor: 'pointer', fontSize: 13, width: '100%',
            }}
          >
            {q}
          </button>
        ))}
      </div>

      <textarea
        value={question}
        onChange={e => setQuestion(e.target.value)}
        onKeyDown={e => { if (e.key === 'Enter' && e.metaKey) ask(); }}
        placeholder="Type your question here..."
        rows={3}
        style={{
          width: '100%', padding: 10, fontSize: 15, borderRadius: 6,
          border: '1px solid #ccc', boxSizing: 'border-box', resize: 'vertical',
        }}
      />
      <button
        onClick={ask}
        disabled={loading || !question.trim()}
        style={{
          marginTop: 8, padding: '10px 24px', fontSize: 15, background: '#000',
          color: '#fff', border: 'none', borderRadius: 6, cursor: loading ? 'wait' : 'pointer',
          opacity: loading || !question.trim() ? 0.5 : 1,
        }}
      >
        {loading ? 'Thinking…' : 'Ask'}
      </button>

      {error && (
        <div style={{ marginTop: 20, padding: 12, background: '#fff0f0', border: '1px solid #fcc', borderRadius: 6, color: '#c00' }}>
          Error: {error}
        </div>
      )}

      {result && (
        <div style={{ marginTop: 24 }}>
          <div style={{ padding: 16, background: '#f0f7ff', border: '1px solid #c0d8f0', borderRadius: 8, marginBottom: 16 }}>
            <strong style={{ fontSize: 13, color: '#555' }}>Answer</strong>
            <p style={{ marginTop: 8, lineHeight: 1.6, whiteSpace: 'pre-wrap' }}>{result.response}</p>
          </div>

          <details style={{ marginBottom: 12 }}>
            <summary style={{ cursor: 'pointer', fontSize: 14, color: '#444', padding: '8px 0' }}>
              Retrieved chunks ({result.context?.length ?? 0})
            </summary>
            {result.context?.map((c, i) => (
              <div key={i} style={{ marginTop: 8, padding: 10, background: '#fafafa', border: '1px solid #eee', borderRadius: 6, fontSize: 13 }}>
                <strong>{i + 1}. {c.title}</strong>
                <span style={{ color: '#888', marginLeft: 8 }}>score: {c.score?.toFixed(4)}</span>
                <p style={{ marginTop: 6, color: '#555', lineHeight: 1.5 }}>{c.chunk?.slice(0, 300)}…</p>
              </div>
            ))}
          </details>

          <details>
            <summary style={{ cursor: 'pointer', fontSize: 14, color: '#444', padding: '8px 0' }}>
              Full JSON response
            </summary>
            <pre style={{
              marginTop: 8, padding: 12, background: '#1e1e1e', color: '#d4d4d4',
              borderRadius: 6, fontSize: 12, overflowX: 'auto', whiteSpace: 'pre-wrap',
            }}>
              {JSON.stringify(result, null, 2)}
            </pre>
          </details>
        </div>
      )}
    </div>
  );
}
