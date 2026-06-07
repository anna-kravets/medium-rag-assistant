export default function handler(req, res) {
  if (req.method !== 'GET') {
    return res.status(405).json({ error: 'Method not allowed' });
  }
  return res.status(200).json({
    chunk_size: parseInt(process.env.CHUNK_SIZE ?? '256'),
    overlap_ratio: parseFloat(process.env.OVERLAP_RATIO ?? '0.3'),
    top_k: parseInt(process.env.TOP_K ?? '10'),
  });
}
