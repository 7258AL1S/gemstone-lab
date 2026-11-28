import type { SVGProps } from 'react';

type Name = 'gem' | 'upload' | 'arrow' | 'close' | 'chip' | 'scan' | 'check' | 'external' | 'image';
const shapes: Record<Name, string> = {
  gem: 'M2.5 9 7 4h10l4.5 5L12 21 2.5 9ZM2.5 9h19M7 4l2 5 3 12 3-12 2-5',
  upload: 'M12 16V4m-4 4 4-4 4 4M4 15v4a1 1 0 0 0 1 1h14a1 1 0 0 0 1-1v-4',
  arrow: 'M4 12h15m-6-6 6 6-6 6', close: 'm6 6 12 12M6 18 18 6',
  chip: 'M8 3v3m4-3v3m4-3v3M8 18v3m4-3v3m4-3v3M3 8h3m-3 4h3m-3 4h3m12-8h3m-3 4h3m-3 4h3M6 6h12v12H6zM9 9h6v6H9z',
  scan: 'M8 3H5a2 2 0 0 0-2 2v3m13-5h3a2 2 0 0 1 2 2v3M8 21H5a2 2 0 0 1-2-2v-3m13 5h3a2 2 0 0 0 2-2v-3M7 12l2.5-3h5l2.5 3-5 5-5-5Z',
  check: 'm5 12 4 4L19 6', external: 'M8 16 17 7M9 7h8v8',
  image: 'M4 5h16v14H4zM4 16l4-4 3 3 3-4 6 5M15 8.5h.01',
};

export function Icon({ name, ...props }: SVGProps<SVGSVGElement> & { name: Name }) {
  return <svg viewBox="0 0 24 24" width="20" height="20" fill="none" stroke="currentColor"
    strokeWidth="1.55" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true" {...props}>
    <path d={shapes[name]} />
  </svg>;
}
