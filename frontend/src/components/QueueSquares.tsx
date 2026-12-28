interface QueueSquaresProps {
  waiting: number;
  maxQueue: number;
}

export function QueueSquares({ waiting, maxQueue }: QueueSquaresProps) {
  return (
    <>
      {Array.from({ length: maxQueue }, (_, i) => (
        <span key={i} className="queue-sq" data-full={i < waiting} />
      ))}
    </>
  );
}
